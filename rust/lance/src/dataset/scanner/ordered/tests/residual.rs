// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

//! Ordered index reads that apply a residual filter above the scan.

use std::time::Duration;

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use lance_arrow::RecordBatchExt;
use lance_core::datatypes::BlobHandling;
use lance_datafusion::exec::execute_plan_with_session_context;

use super::*;
use crate::blob::{BlobArrayBuilder, blob_field};
use crate::dataset::NewColumnTransform;
use crate::dataset::builder::DatasetBuilder;
use crate::io::exec::LanceFilterExec;
use crate::session::Session;

#[derive(Debug)]
struct Row {
    id: i32,
    ts: Option<i32>,
    v: Option<i64>,
    text: String,
}

async fn live_rows(dataset: &Dataset) -> Vec<Row> {
    let batch = dataset
        .scan()
        .project(&["id", "ts", "v", "text"])
        .unwrap()
        .try_into_batch()
        .await
        .unwrap();
    let (ids, ts, v, text) = (
        batch["id"].as_primitive::<Int32Type>(),
        batch["ts"].as_primitive::<Int32Type>(),
        batch["v"].as_primitive::<Int64Type>(),
        batch["text"].as_string::<i32>(),
    );
    (0..batch.num_rows())
        .map(|row| Row {
            id: ids.value(row),
            ts: ts.is_valid(row).then(|| ts.value(row)),
            v: v.is_valid(row).then(|| v.value(row)),
            text: text.value(row).to_owned(),
        })
        .collect()
}

fn ids(batch: &RecordBatch) -> Vec<i32> {
    batch["id"].as_primitive::<Int32Type>().values().to_vec()
}

fn sorted_ids(
    rows: Vec<Row>,
    keep: fn(&Row) -> bool,
    ordering: &ColumnOrdering,
    offset: usize,
    limit: usize,
) -> Vec<i32> {
    let mut kept = rows.into_iter().filter(keep).collect::<Vec<_>>();
    kept.sort_by(|a, b| {
        let by_key = match (a.ts, b.ts) {
            (Some(a), Some(b)) if ordering.ascending => a.cmp(&b),
            (Some(a), Some(b)) => b.cmp(&a),
            (a, b) if ordering.nulls_first => a.is_some().cmp(&b.is_some()),
            (a, b) => b.is_some().cmp(&a.is_some()),
        };
        by_key.then(a.id.cmp(&b.id))
    });
    kept.into_iter()
        .skip(offset)
        .take(limit)
        .map(|row| row.id)
        .collect()
}

/// The plan of a scan that the ordered read serves.
async fn served_plan(scanner: &Scanner) -> String {
    let plan = scanner.explain_plan(false).await.unwrap();
    assert!(plan.contains("OrderedIndexScan"), "not served: {plan}");
    plan
}

/// Asserts the reason `auto` prints when it leaves a filter with an index search to the sort.
async fn assert_left_to_the_sort(scanner: &Scanner) {
    let verbose_plan = scanner.explain_plan(true).await.unwrap();
    let declined = verbose_plan.lines().last().unwrap();
    assert!(
        declined.starts_with(
            "OrderedIndexScan declined: column 'ts' cannot be read in key order from an \
             index because ordered_index=auto leaves filter `"
        ) && declined
            .ends_with("` to the sort, which can use the filter's index search to read fewer rows"),
        "{verbose_plan}"
    );
}

async fn index_id(dataset: &mut Dataset) {
    dataset
        .create_index(&["id"], IndexType::BTree, None, &btree(), false)
        .await
        .unwrap();
}

/// 8,192 rows in two fragments with distinct keys and no NULL.
async fn many_rows() -> Dataset {
    let ids = 0..8192;
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(ids.clone())) as ArrayRef,
        ),
        (
            "ts",
            Arc::new(Int32Array::from_iter_values(
                ids.clone().map(|id| id * 37 % 8192),
            )),
        ),
        (
            "v",
            Arc::new(Int64Array::from_iter_values(ids.clone().map(i64::from))),
        ),
        (
            "text",
            Arc::new(StringArray::from_iter_values(
                ids.map(|id| if id % 2 == 0 { "even" } else { "odd" }),
            )),
        ),
    ])
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 4096,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["ts"],
            IndexType::BTree,
            Some(INDEX.into()),
            &btree(),
            false,
        )
        .await
        .unwrap();
    dataset
}

#[derive(Clone, Copy, Debug)]
enum Rows {
    Indexed,
    MoreDeleted,
    Segmented,
    AllNullColumn,
    /// `Indexed` with a B-tree on `id`.
    IdIndexed,
    Many,
    /// `Many` with a B-tree on `id`.
    ManyIdIndexed,
}

impl Rows {
    async fn dataset(self) -> Dataset {
        match self {
            Self::Indexed => dataset(WriteParams::default()).await,
            Self::MoreDeleted => {
                let mut dataset = dataset(WriteParams::default()).await;
                dataset.delete("id % 5 = 0").await.unwrap();
                dataset
            }
            Self::Segmented => segmented_dataset("memory://", &[&[0], &[1], &[2]]).await,
            Self::AllNullColumn => {
                let mut dataset = dataset(WriteParams::default()).await;
                let column = Field::new("w", DataType::Int64, true);
                dataset
                    .add_columns(
                        NewColumnTransform::AllNulls(Arc::new(Schema::new(vec![column]))),
                        None,
                        None,
                    )
                    .await
                    .unwrap();
                dataset
            }
            Self::IdIndexed => {
                let mut dataset = dataset(WriteParams::default()).await;
                index_id(&mut dataset).await;
                dataset
            }
            Self::Many => many_rows().await,
            Self::ManyIdIndexed => {
                let mut dataset = many_rows().await;
                index_id(&mut dataset).await;
                dataset
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    Ordered,
    FallsBack,
    Required,
}

type Keep = fn(&Row) -> bool;

// Each case fixes the mode through `Read`. Only `required` takes a residual beside a search
// of another index, which is a row mask on the scan line, `filter=`.
#[rstest]
#[case::half(
    Rows::Indexed,
    "text = 'even'",
    |row: &Row| row.text == "even",
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Ordered, r#"OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=40, residual=text = Utf8("even")"#)
)]
#[case::one_percent(
    Rows::Indexed,
    "id % 100 = 7",
    |row: &Row| row.id % 100 == 7,
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::FallsBack, "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=40, residual=CAST(id AS Int64) % Int64(100) = Int64(7)")
)]
#[case::none(
    Rows::Indexed,
    "id < 0",
    |row: &Row| row.id < 0,
    ColumnOrdering::desc_nulls_last("ts".into()),
    (10, 0),
    (Read::FallsBack, "OrderedIndexScan: index=ts_idx, order=[ts DESC NULLS LAST], fetch=40, residual=id < Int32(0)")
)]
#[case::nullable_column(
    Rows::Indexed,
    "v > 1500",
    |row: &Row| row.v.is_some_and(|v| v > 1500),
    ColumnOrdering::desc_nulls_first("ts".into()),
    (10, 0),
    (Read::Ordered, "OrderedIndexScan: index=ts_idx, order=[ts DESC NULLS FIRST], fetch=40, residual=v > Int64(1500)")
)]
#[case::order_column_and_another(
    Rows::Indexed,
    "ts % 4 = 0 OR id % 2 = 0",
    |row: &Row| row.ts.is_some_and(|ts| ts % 4 == 0) || row.id % 2 == 0,
    ColumnOrdering::asc_nulls_first("ts".into()),
    (10, 0),
    (Read::Ordered, "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS FIRST], fetch=40, residual=CAST(ts AS Int64) % Int64(4) = Int64(0) OR CAST(id AS Int64) % Int64(2) = Int64(0)")
)]
#[case::search_and_residual(
    Rows::Indexed,
    "ts > 100 AND text = 'odd'",
    |row: &Row| row.ts.is_some_and(|ts| ts > 100) && row.text == "odd",
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Ordered, r#"OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=40, query=ts > 100, residual=text = Utf8("odd")"#)
)]
#[case::deletions(
    Rows::MoreDeleted,
    "text = 'even'",
    |row: &Row| row.text == "even",
    ColumnOrdering::desc_nulls_last("ts".into()),
    (10, 0),
    (Read::Ordered, r#"OrderedIndexScan: index=ts_idx, order=[ts DESC NULLS LAST], fetch=40, residual=text = Utf8("even")"#)
)]
#[case::segments(
    Rows::Segmented,
    "text = 'odd'",
    |row: &Row| row.text == "odd",
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Ordered, r#"OrderedIndexScan: index=ts_idx, segments=3, order=[ts ASC NULLS LAST], fetch=40, residual=text = Utf8("odd")"#)
)]
#[case::offset(
    Rows::Indexed,
    "text = 'even'",
    |row: &Row| row.text == "even",
    ColumnOrdering::asc_nulls_last("ts".into()),
    (5, 4),
    (Read::Ordered, r#"OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=36, residual=text = Utf8("even")"#)
)]
#[case::row_id(
    Rows::Indexed,
    "_rowid >= 4294967296",
    |row: &Row| row.id >= 100,
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Ordered, "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=40, residual=_rowid >= UInt64(4294967296)")
)]
#[case::row_address(
    Rows::Indexed,
    "_rowaddr < 4294967296",
    |row: &Row| row.id < 100,
    ColumnOrdering::desc_nulls_last("ts".into()),
    (10, 0),
    (Read::Ordered, "OrderedIndexScan: index=ts_idx, order=[ts DESC NULLS LAST], fetch=40, residual=_rowaddr < UInt64(4294967296)")
)]
#[case::budget_trip(
    Rows::Indexed,
    "ts % 50 = 7 OR ts > 250",
    |row: &Row| row.ts.is_some_and(|ts| ts % 50 == 7 || ts > 250),
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::FallsBack, "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=40, residual=CAST(ts AS Int64) % Int64(50) = Int64(7) OR ts > Int32(250)")
)]
#[case::required(
    Rows::Indexed,
    "ts % 50 = 7 OR ts > 250",
    |row: &Row| row.ts.is_some_and(|ts| ts % 50 == 7 || ts > 250),
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Required, "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], residual=CAST(ts AS Int64) % Int64(50) = Int64(7) OR ts > Int32(250)")
)]
#[case::required_search_and_residual(
    Rows::Indexed,
    "ts > 100 AND text = 'odd'",
    |row: &Row| row.ts.is_some_and(|ts| ts > 100) && row.text == "odd",
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Required, r#"OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], query=ts > 100, residual=text = Utf8("odd")"#)
)]
#[case::all_null_column(
    Rows::AllNullColumn,
    "w IS NULL",
    |_: &Row| true,
    ColumnOrdering::desc_nulls_last("ts".into()),
    (10, 0),
    (Read::Ordered, "OrderedIndexScan: index=ts_idx, order=[ts DESC NULLS LAST], fetch=40, residual=w IS NULL")
)]
#[case::row_share(
    Rows::Many,
    "ts % 8 = 6",
    |row: &Row| row.ts.is_some_and(|ts| ts % 8 == 6),
    ColumnOrdering::asc_nulls_last("ts".into()),
    (1, 0),
    (Read::Ordered, "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=8, residual=CAST(ts AS Int64) % Int64(8) = Int64(6)")
)]
#[case::required_mask_and_residual(
    Rows::ManyIdIndexed,
    "id < 7000 AND text = 'even'",
    |row: &Row| row.id < 7000 && row.text == "even",
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Required, r#"OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], filter=[id < 7000]@id_idx(BTree), residual=text = Utf8("even")"#)
)]
#[case::required_small_mask_and_residual(
    Rows::IdIndexed,
    "id < 100 AND text = 'even'",
    |row: &Row| row.id < 100 && row.text == "even",
    ColumnOrdering::desc_nulls_last("ts".into()),
    (10, 0),
    (Read::Required, r#"OrderedIndexScan: index=ts_idx, order=[ts DESC NULLS LAST], filter=[id < 100]@id_idx(BTree), residual=text = Utf8("even")"#)
)]
#[case::required_two_index_searches_and_residual(
    Rows::IdIndexed,
    "ts > 100 AND id < 200 AND text = 'even'",
    |row: &Row| row.ts.is_some_and(|ts| ts > 100) && row.id < 200 && row.text == "even",
    ColumnOrdering::asc_nulls_last("ts".into()),
    (10, 0),
    (Read::Required, r#"OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], query=ts > 100, filter=[id < 200]@id_idx(BTree), residual=text = Utf8("even")"#)
)]
#[tokio::test]
async fn test_ordered_residual(
    #[case] rows: Rows,
    #[case] filter: &str,
    #[case] keep: Keep,
    #[case] ordering: ColumnOrdering,
    #[case] limit_offset: (i64, i64),
    #[case] expect: (Read, &str),
    #[values(false, true)] covered: bool,
) {
    let mut dataset = rows.dataset().await;
    if covered {
        cover_v(&mut dataset).await;
    }
    let (limit, offset) = limit_offset;
    let (read, scan_line) = expect;
    let configure = |scanner: &mut Scanner| {
        scanner
            .project(&["id", "ts", "v"])
            .unwrap()
            .filter(filter)
            .unwrap()
            .order_by(Some(vec![ordering.clone()]))
            .unwrap()
            .limit(Some(limit), Some(offset))
            .unwrap()
            .ordered_index(match read {
                Read::Required => OrderedIndexMode::Required,
                Read::Ordered | Read::FallsBack => OrderedIndexMode::Auto,
            });
    };
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    let plan = served_plan(&scanner).await;
    assert!(plan.lines().any(|line| line.trim() == scan_line), "{plan}");
    let filter_fetch = format!(", fetch={}", limit + offset);
    assert!(
        plan.lines().any(|line| {
            line.trim_start().starts_with("FilterExec: ") && line.ends_with(&filter_fetch)
        }),
        "{plan}"
    );
    let mut filters = Vec::new();
    scanner
        .create_plan()
        .await
        .unwrap()
        .apply(|node| {
            if let Some(filter) = node.downcast_ref::<LanceFilterExec>() {
                filters.push((filter.expr().to_string(), filter.filter.fetch()));
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    let (_, residual) = scan_line.split_once("residual=").unwrap();
    assert!(
        filters.contains(&(residual.to_owned(), Some((limit + offset) as usize))),
        "{filters:?}"
    );
    assert_eq!(
        plan.contains("OrderedFallback: limit="),
        read != Read::Required,
        "{plan}"
    );
    let analyzed = scanner.analyze_plan().await.unwrap();
    let fallback = match read {
        Read::Ordered => Some("ordered_fallback=false"),
        Read::FallsBack => Some("ordered_fallback=true"),
        Read::Required => None,
    };
    assert_eq!(
        fallback.is_some_and(|fallback| analyzed.contains(fallback)),
        fallback.is_some(),
        "{analyzed}"
    );
    assert!(
        fallback.is_some() || !analyzed.contains("ordered_fallback"),
        "{analyzed}"
    );
    // A required read walks the index. It never takes the rows of a small mask and sorts.
    let scan_metrics = analyzed
        .lines()
        .find(|line| line.trim_start().starts_with("OrderedIndexScan: "))
        .unwrap();
    assert!(
        read != Read::Required
            || (scan_metrics.contains("rows_scanned=")
                && !scan_metrics.contains("sparse_take_rows=")),
        "{analyzed}"
    );

    let expected = sorted_ids(
        live_rows(&dataset).await,
        keep,
        &ordering,
        offset as usize,
        limit as usize,
    );
    assert!(
        !expected.is_empty() || filter == "id < 0",
        "{filter} keeps live rows"
    );
    assert_eq!(
        ids(&scanner.try_into_batch().await.unwrap()),
        expected,
        "{plan}"
    );

    let mut sorted = dataset.scan();
    configure(&mut sorted);
    sorted.ordered_index(OrderedIndexMode::Off);
    let sorted_plan = sorted.explain_plan(false).await.unwrap();
    assert!(!sorted_plan.contains("OrderedIndexScan"), "{sorted_plan}");
    assert_eq!(ids(&sorted.try_into_batch().await.unwrap()), expected);
}

// The sort can use an index search of the filter to read fewer rows, so `auto` keeps the
// sort for a residual beside such a search. `required` reads in key order.
#[rstest]
#[case::another_index(
    "id < 100 AND text = 'even'",
    r#"filter=[id < 100]@id_idx(BTree), residual=text = Utf8("even")"#
)]
#[case::order_column_and_another_index(
    "ts > 100 AND id < 200 AND text = 'even'",
    r#"query=ts > 100, filter=[id < 200]@id_idx(BTree), residual=text = Utf8("even")"#
)]
// A negation of a search of the order column is no pruning search, so it is a row mask.
// The row whose `ts` is 4 is live and has an even id, so it is on the page without the mask.
#[case::negation_on_the_order_column(
    "ts != 4 AND text = 'even'",
    r#"order=[ts ASC NULLS LAST], filter=NOT([ts = 4]@ts_idx(BTree)), residual=text = Utf8("even")"#
)]
#[tokio::test]
async fn test_ordered_residual_beside_an_index_search(
    #[case] filter: &str,
    #[case] required_scan: &str,
) {
    let dataset = Rows::IdIndexed.dataset().await;
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .project(&["id", "ts"])
            .unwrap()
            .filter(filter)
            .unwrap();
    };
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert!(sorted_plan.contains("ScalarIndexQuery"), "{sorted_plan}");
    assert_eq!(sorted_rows.num_rows(), 10);
    let (plan, rows) = scan(&dataset, &configure, OrderedIndexMode::Auto).await;
    assert_eq!(plan, sorted_plan);
    assert_eq!(rows, sorted_rows);
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    assert_left_to_the_sort(&scanner).await;

    scanner.ordered_index(OrderedIndexMode::Required);
    let required_plan = served_plan(&scanner).await;
    assert!(
        required_plan.contains(required_scan) && !required_plan.contains("OrderedFallback"),
        "{required_plan}"
    );
    // No kept row has a NULL key, so no two rows tie.
    assert_eq!(scanner.try_into_batch().await.unwrap(), sorted_rows);
}

#[tokio::test]
async fn test_ordered_residual_on_a_derived_column() {
    let dataset = Rows::Segmented.dataset().await;
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .project_with_transform(&[("id", "id"), ("ts", "ts"), ("double_id", "id * 2")])
            .unwrap()
            .filter("double_id < 200")
            .unwrap();
    };
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert!(!sorted_plan.contains("OrderedIndexScan"), "{sorted_plan}");
    let expected = sorted_ids(
        live_rows(&dataset).await,
        |row: &Row| row.id * 2 < 200,
        &ColumnOrdering::asc_nulls_last("ts".into()),
        0,
        10,
    );
    assert_eq!(expected.len(), 10);
    assert_eq!(ids(&sorted_rows), expected);
    for (mode, fetch) in [
        (OrderedIndexMode::Auto, "fetch=40, "),
        (OrderedIndexMode::Required, ""),
    ] {
        let mut scanner = dataset.scan();
        configure(&mut scanner);
        scanner.ordered_index(mode);
        let plan = served_plan(&scanner).await;
        let scan_line = format!(
            "OrderedIndexScan: index=ts_idx, segments=3, order=[ts ASC NULLS LAST], \
             {fetch}residual=id * Int32(2) < Int32(200)"
        );
        assert!(plan.lines().any(|line| line.trim() == scan_line), "{plan}");
        assert_eq!(
            scanner.try_into_batch().await.unwrap(),
            sorted_rows,
            "{plan}"
        );
    }
}

// A scan without a residual keeps the plan it has without this feature, line for line.
#[rstest]
#[case::filtered_limit(|scanner: &mut Scanner| {
    scanner.filter("text = 'even'").unwrap().limit(Some(10), None).unwrap();
}, &[
    "ProjectionExec: expr=[id@0 as id, ts@1 as ts]",
    r#"  LanceRead: uri=data, projection=[id, ts, text], num_fragments=3, range_before=None, range_after=Some(0..10), row_id=true, row_addr=false, full_filter=text = Utf8("even"), refine_filter=text = Utf8("even")"#,
])]
#[case::filtered_take_limit(|scanner: &mut Scanner| {
    scanner
        .filter("_rowid IN (1, 2, 3, 4) AND text = 'even'")
        .unwrap()
        .limit(Some(2), None)
        .unwrap();
}, &[
    "ProjectionExec: expr=[id@0 as id, ts@1 as ts]",
    "  GlobalLimitExec: skip=0, fetch=2",
    "    FilterExec: text@3 = even",
    "      LanceRead: uri=data, projection=[text], source=stream(_rowaddr)",
    "        LanceRead: uri=data, projection=[id, ts], num_fragments=3, range_before=None, range_after=None, row_id=false, row_addr=true, full_filter=--, refine_filter=--",
    "          RecordBatchExec: rows=2, columns=3",
])]
#[case::ordered_read(|scanner: &mut Scanner| {
    order_by_ts(scanner);
}, &[
    "ProjectionExec: expr=[id@2 as id, ts@0 as ts]",
    "  LanceRead: uri=data, projection=[id], source=stream(_rowaddr)",
    "    OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=10",
])]
#[case::ordered_search(|scanner: &mut Scanner| {
    order_by_ts(scanner).filter("ts BETWEEN 20 AND 80").unwrap();
}, &[
    "ProjectionExec: expr=[id@2 as id, ts@0 as ts]",
    "  LanceRead: uri=data, projection=[id], source=stream(_rowaddr)",
    "    OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=10, query=ts >= 20 && ts <= 80",
])]
#[case::ordered_mask(|scanner: &mut Scanner| {
    order_by_ts(scanner).filter("id < 100").unwrap();
}, &[
    "ProjectionExec: expr=[id@2 as id, ts@0 as ts]",
    "  LanceRead: uri=data, projection=[id], source=stream(_rowaddr)",
    "    OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=10, filter=[id < 100]@id_idx(BTree)",
])]
#[case::ordered_search_and_mask(|scanner: &mut Scanner| {
    order_by_ts(scanner).filter("ts > 100 AND id < 200").unwrap();
}, &[
    "ProjectionExec: expr=[id@2 as id, ts@0 as ts]",
    "  LanceRead: uri=data, projection=[id], source=stream(_rowaddr)",
    "    OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=10, query=ts > 100, filter=[id < 200]@id_idx(BTree)",
])]
#[tokio::test]
async fn test_ordered_residual_absent_keeps_plans(
    #[case] configure: fn(&mut Scanner),
    #[case] expected: &[&str],
) {
    let dataset = Rows::IdIndexed.dataset().await;
    let mut scanner = dataset.scan();
    scanner
        .project(&["id", "ts"])
        .unwrap()
        .target_parallelism(1);
    configure(&mut scanner);
    let plan = scanner.explain_plan(false).await.unwrap();
    assert_eq!(plan.lines().collect::<Vec<_>>(), expected);
}

// The filter stops each partition at the fetch, and the global limit above it picks the page.
// `auto` takes the read when the page is one batch. `required` takes it at any batch size.
#[rstest]
#[case::auto_one_batch(OrderedIndexMode::Auto, 2100)]
#[case::required_small_batches(OrderedIndexMode::Required, 1024)]
#[tokio::test]
async fn test_ordered_residual_limits_rows_across_partitions(
    #[case] mode: OrderedIndexMode,
    #[case] batch_size: usize,
) {
    let dataset = Rows::Many.dataset().await;
    let mut scanner = dataset.scan();
    scanner
        .project(&["id", "ts"])
        .unwrap()
        .filter("text = 'even'")
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_last("ts".into())]))
        .unwrap()
        .limit(Some(2100), None)
        .unwrap()
        .batch_size(batch_size)
        .target_parallelism(4)
        .ordered_index(mode);
    let mut sorted = scanner.clone();
    sorted.ordered_index(OrderedIndexMode::Off);
    served_plan(&scanner).await;
    let analyzed = scanner.analyze_plan().await.unwrap();
    // Under `auto` the ordered plan is the fallback's first child, so its lines come before
    // the scan's.
    let (above_the_scan, _) = analyzed.split_once("OrderedIndexScan: ").unwrap();
    let above_the_scan = above_the_scan
        .lines()
        .map(str::trim_start)
        .collect::<Vec<_>>();
    let filter = above_the_scan
        .iter()
        .position(|line| line.starts_with("FilterExec: ") && line.contains(", fetch=2100,"))
        .unwrap_or_else(|| panic!("{analyzed}"));
    // The filter's input is the repartition, so each of the four partitions has its own stop.
    let filter_input = above_the_scan[filter + 1];
    assert!(
        filter_input.starts_with("RepartitionExec: ")
            && filter_input.contains("RoundRobinBatch(4)"),
        "{analyzed}"
    );
    assert_eq!(
        analyzed.contains("ordered_fallback=false"),
        mode == OrderedIndexMode::Auto,
        "{analyzed}"
    );
    let rows = scanner.try_into_batch().await.unwrap();
    assert_eq!(rows.num_rows(), 2100);
    assert_eq!(rows, sorted.try_into_batch().await.unwrap());
}

// Under `auto` a node holds the rows of the ordered read until that read ends. A page of at
// most one batch is read in key order, and a larger one is left to the sort. `required` has
// no such node.
#[rstest]
#[tokio::test]
async fn test_ordered_residual_page_is_at_most_one_batch(
    #[values(None, Some(16))] batch_size: Option<usize>,
    #[values(false, true)] one_row_more: bool,
) {
    let dataset = Rows::Indexed.dataset().await;
    let mut scanner = dataset.scan();
    if let Some(batch_size) = batch_size {
        scanner.batch_size(batch_size);
    }
    let batch_size = scanner.get_batch_size();
    let fetch = batch_size + usize::from(one_row_more);
    // The page is under the 10,000 threshold, and no kept row has a NULL key.
    scanner
        .project(&["id", "ts"])
        .unwrap()
        .filter("ts % 2 = 0")
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_last("ts".into())]))
        .unwrap()
        .limit(Some(fetch as i64 - 5), Some(5))
        .unwrap();
    let mut sorted = scanner.clone();
    sorted.ordered_index(OrderedIndexMode::Off);
    let sorted_plan = sorted.explain_plan(false).await.unwrap();
    let sorted_rows = sorted.try_into_batch().await.unwrap();
    assert!(sorted_rows.num_rows() > 0);
    if one_row_more {
        assert_eq!(scanner.explain_plan(false).await.unwrap(), sorted_plan);
        let verbose_plan = scanner.explain_plan(true).await.unwrap();
        let declined = format!(
            "OrderedIndexScan declined: column 'ts' cannot be read in key order from an index \
             because ordered_index=auto holds the page of a read with a residual, and offset \
             plus limit {fetch} exceeds the batch size {batch_size}"
        );
        assert_eq!(
            verbose_plan.lines().last().unwrap(),
            declined,
            "{verbose_plan}"
        );
        assert_eq!(scanner.try_into_batch().await.unwrap(), sorted_rows);
        scanner.ordered_index(OrderedIndexMode::Required);
        let required_plan = served_plan(&scanner).await;
        assert!(
            !required_plan.contains("OrderedFallback"),
            "{required_plan}"
        );
    } else {
        let plan = served_plan(&scanner).await;
        let fallback = format!("OrderedFallback: limit={}", fetch - 5);
        assert!(plan.contains(&fallback), "{plan}");
        // A page of 16 rows is in the budget of 64. The dataset has fewer matches than
        // the default batch size, so that page comes from the sort.
        let analyzed = scanner.analyze_plan().await.unwrap();
        let fell_back = format!("ordered_fallback={}", fetch > 16);
        assert!(analyzed.contains(&fell_back), "{analyzed}");
    }
    assert_eq!(scanner.try_into_batch().await.unwrap(), sorted_rows);
}

// The batch rule is the last check, so a scan with no index to read in key order still
// says so, whatever its page.
#[tokio::test]
async fn test_ordered_decline_page_above_one_batch_keeps_the_index_reason() {
    let dataset = Rows::Indexed.dataset().await;
    let mut scanner = dataset.scan();
    scanner
        .project(&["v"])
        .unwrap()
        .filter("v % 2 = 0")
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_last("v".into())]))
        .unwrap()
        .limit(Some(17), None)
        .unwrap()
        .batch_size(16);
    let verbose_plan = scanner.explain_plan(true).await.unwrap();
    let declined = verbose_plan.lines().last().unwrap();
    assert!(
        declined.starts_with(
            "OrderedIndexScan declined: column 'v' has no ordered index that this scan can read"
        ),
        "{verbose_plan}"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchSizeFrom {
    Scanner,
    /// The plan is built without a session and runs under one.
    Session,
    /// The plan is built with the session it runs under.
    PlanningSession,
}

// A take sizes its batches from the scanner's `batch_size` and not from the session's, so
// the session cases filter and project only the sort column, which needs no take. Under
// `auto` a page is at most one batch of the scanner's size, so the scanner cases run a
// required read.
#[rstest]
#[case::required_residual_filter(
    BatchSizeFrom::Scanner,
    "text = 'even'",
    &["id", "ts"],
    OrderedIndexMode::Required,
    None
)]
#[case::required_mask_and_residual(
    BatchSizeFrom::Scanner,
    "id < 250 AND text = 'even'",
    &["id", "ts"],
    OrderedIndexMode::Required,
    None
)]
#[case::session_residual_filter(
    BatchSizeFrom::Session,
    "ts % 2 = 0",
    &["ts"],
    OrderedIndexMode::Auto,
    Some(false)
)]
#[case::session_required_residual_filter(
    BatchSizeFrom::Session,
    "ts % 2 = 0",
    &["ts"],
    OrderedIndexMode::Required,
    None
)]
#[case::session_falls_back(
    BatchSizeFrom::Session,
    "ts % 50 = 7 OR ts > 250",
    &["ts"],
    OrderedIndexMode::Auto,
    Some(true)
)]
#[case::planning_session_residual_filter(
    BatchSizeFrom::PlanningSession,
    "ts % 2 = 0",
    &["ts"],
    OrderedIndexMode::Auto,
    Some(false)
)]
#[case::planning_session_falls_back(
    BatchSizeFrom::PlanningSession,
    "ts % 50 = 7 OR ts > 250",
    &["ts"],
    OrderedIndexMode::Auto,
    Some(true)
)]
#[tokio::test]
async fn test_ordered_residual_honors_batch_size(
    #[case] batch_size_from: BatchSizeFrom,
    #[case] filter: &str,
    #[case] projection: &[&str],
    #[case] mode: OrderedIndexMode,
    #[case] falls_back: Option<bool>,
    #[values(1, 4)] target_parallelism: usize,
) {
    let batch_size = 3;
    let dataset = Rows::IdIndexed.dataset().await;
    let mut scanner = dataset.scan();
    order_by_ts(&mut scanner)
        .project(projection)
        .unwrap()
        .filter(filter)
        .unwrap()
        .target_parallelism(target_parallelism)
        .ordered_index(mode);
    if batch_size_from == BatchSizeFrom::Scanner {
        scanner.batch_size(batch_size);
    }
    let mut sorted = scanner.clone();
    sorted.ordered_index(OrderedIndexMode::Off);
    let plan = served_plan(&scanner).await;
    assert!(plan.contains("residual="), "{plan}");
    if let Some(falls_back) = falls_back {
        let analyzed = scanner.analyze_plan().await.unwrap();
        assert!(
            analyzed.contains(&format!("ordered_fallback={falls_back}")),
            "{analyzed}"
        );
    }
    let batches = match batch_size_from {
        BatchSizeFrom::Scanner => scanner
            .try_into_stream()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap(),
        BatchSizeFrom::Session | BatchSizeFrom::PlanningSession => {
            let config = SessionConfig::new().with_batch_size(batch_size);
            let session = SessionContext::new_with_config(config);
            let plan = if batch_size_from == BatchSizeFrom::Session {
                scanner.create_plan().await.unwrap()
            } else {
                let state = session.state();
                scanner.create_plan_with_session(&state).await.unwrap()
            };
            execute_plan_with_session_context(plan, LanceExecutionOptions::default(), &session)
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        }
    };
    let sizes = batches
        .iter()
        .map(RecordBatch::num_rows)
        .collect::<Vec<_>>();
    assert!(
        sizes.iter().all(|&rows| rows <= batch_size),
        "batch sizes {sizes:?} exceed batch_size {batch_size}\n{plan}"
    );
    let rows = concat_batches(&batches[0].schema(), &batches).unwrap();
    assert_eq!(rows.num_rows(), 10);
    assert_eq!(rows, sorted.try_into_batch().await.unwrap());
}

#[rstest]
#[case::ordered("ts % 2 = 0", "ordered_fallback=false")]
#[case::falls_back("ts % 50 = 7 OR ts > 250", "ordered_fallback=true")]
#[tokio::test]
async fn test_ordered_residual_keeps_schema_metadata(#[case] filter: &str, #[case] fallback: &str) {
    let batch = rows(0..ROWS);
    let schema = Arc::new(
        batch
            .schema()
            .as_ref()
            .clone()
            .with_metadata(HashMap::from([("format".into(), "test".into())])),
    );
    let batch = RecordBatch::try_new(schema.clone(), batch.columns().to_vec()).unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: FRAGMENT_ROWS,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["ts"],
            IndexType::BTree,
            Some(INDEX.into()),
            &btree(),
            false,
        )
        .await
        .unwrap();
    delete(&mut dataset).await;
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .project(&["ts"])
            .unwrap()
            .filter(filter)
            .unwrap();
    };
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    served_plan(&scanner).await;
    let analyzed = scanner.analyze_plan().await.unwrap();
    assert!(analyzed.contains(fallback), "{analyzed}");
    let mut sorted = dataset.scan();
    configure(&mut sorted);
    let expected = sorted
        .ordered_index(OrderedIndexMode::Off)
        .try_into_batch()
        .await
        .unwrap();
    assert_eq!(expected.schema().metadata()["format"], "test");
    assert_eq!(scanner.try_into_batch().await.unwrap(), expected);
}

#[tokio::test]
async fn test_ordered_residual_with_ignored_indices() {
    let dataset = Rows::IdIndexed.dataset().await;
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .filter("id < 100")
            .unwrap()
            .with_ignored_scalar_indices(["id_idx"]);
    };
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    let plan = served_plan(&scanner).await;
    let rows = scanner.try_into_batch().await.unwrap();
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    let fallback = sorted_plan
        .lines()
        .map(|line| format!("  {line}\n"))
        .collect::<String>();
    assert!(
        plan.starts_with("OrderedFallback: limit=10\n")
            && plan.contains(
                "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=40, \
                 residual=id < Int32(100)"
            )
            && plan.ends_with(&fallback),
        "{plan}"
    );
    let (required_plan, required_rows) =
        scan(&dataset, &configure, OrderedIndexMode::Required).await;
    assert!(
        required_plan.contains(
            "OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], \
             residual=id < Int32(100)"
        ) && !required_plan.contains("OrderedFallback"),
        "{required_plan}"
    );
    assert_eq!(rows, sorted_rows);
    assert_eq!(required_rows, sorted_rows);

    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .filter("ts > 5")
            .unwrap()
            .with_ignored_scalar_indices([INDEX]);
    };
    let expect = Expect::Sort {
        reason_prefix: IGNORED_TS_INDEX,
    };
    assert_ordered_read(&dataset, configure, expect).await;
}

// Every read overdraws a limit of one byte, and the budget lets one scan at a time do
// that. A read that waited for memory held by another read of its own scan would hang.
#[rstest]
#[case::ordered("text = 'even'", OrderedIndexMode::Auto, "ordered_fallback=false")]
#[case::falls_back("id % 100 = 7", OrderedIndexMode::Auto, "ordered_fallback=true")]
#[case::required("id % 100 = 7", OrderedIndexMode::Required, "residual=")]
#[tokio::test]
async fn test_ordered_residual_reads_under_a_read_memory_limit(
    #[case] filter: &str,
    #[case] mode: OrderedIndexMode,
    #[case] analyzed_plan_has: &str,
) {
    let tempdir = TempStrDir::default();
    let unlimited = segmented_dataset(tempdir.as_str(), ONE_SEGMENT).await;
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .project(&["id", "ts", "v"])
            .unwrap()
            .filter(filter)
            .unwrap();
    };
    let (_, expected) = scan(&unlimited, &configure, OrderedIndexMode::Off).await;
    assert!(expected.num_rows() > 0);

    let session = Arc::new(Session::default().with_read_memory_limit(1));
    let limited = DatasetBuilder::from_uri(tempdir.as_str())
        .with_session(session.clone())
        .load()
        .await
        .unwrap();
    let mut scanner = limited.scan();
    configure(&mut scanner);
    scanner.ordered_index(mode);
    served_plan(&scanner).await;
    let read = async {
        let analyzed = scanner.analyze_plan().await.unwrap();
        (analyzed, scanner.try_into_batch().await.unwrap())
    };
    let (analyzed, rows) = tokio::time::timeout(Duration::from_secs(60), read)
        .await
        .unwrap();
    assert!(
        analyzed.contains("OrderedIndexScan") && analyzed.contains(analyzed_plan_has),
        "{analyzed}"
    );
    assert_eq!(rows, expected);
    let budget = session.read_budget().unwrap();
    assert!(budget.stats().peak_reserved_bytes > 0, "{analyzed}");
    assert_eq!((budget.reserved_bytes(), budget.waiting_readers()), (0, 0));
}

// The residual filter reads a blob's descriptor, and the scan returns the blob's bytes.
#[rstest]
#[case::ordered("b.kind = 0", 10, "ordered_fallback=false")]
#[case::falls_back("b.kind IS NULL AND id % 100 = 7", 1, "ordered_fallback=true")]
#[tokio::test]
async fn test_ordered_residual_on_a_blob_descriptor(
    #[case] filter: &str,
    #[case] matches: usize,
    #[case] fallback: &str,
) {
    let mut blobs = BlobArrayBuilder::new(ROWS as usize);
    for id in 0..ROWS {
        if id % 7 == 0 {
            blobs.push_null().unwrap();
        } else {
            blobs.push_bytes([id as u8]).unwrap();
        }
    }
    let batch = rows(0..ROWS)
        .try_with_column(blob_field("b", true), blobs.finish().unwrap())
        .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: FRAGMENT_ROWS,
            data_storage_version: Some(LanceFileVersion::Stable),
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["ts"],
            IndexType::BTree,
            Some(INDEX.into()),
            &btree(),
            false,
        )
        .await
        .unwrap();
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .project(&["id", "b"])
            .unwrap()
            .blob_handling(BlobHandling::AllBinary)
            .filter(filter)
            .unwrap();
    };
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert!(!sorted_plan.contains("OrderedIndexScan"), "{sorted_plan}");
    assert_eq!(sorted_rows.num_rows(), matches);
    assert_eq!(sorted_rows["b"].data_type(), &DataType::LargeBinary);
    for mode in [OrderedIndexMode::Auto, OrderedIndexMode::Required] {
        let mut scanner = dataset.scan();
        configure(&mut scanner);
        scanner.ordered_index(mode);
        let plan = served_plan(&scanner).await;
        assert!(
            plan.contains("OrderedIndexScan: index=ts_idx")
                && plan.contains("residual=get_field(b, "),
            "{plan}"
        );
        assert_eq!(
            scanner.try_into_batch().await.unwrap(),
            sorted_rows,
            "{plan}"
        );
    }
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    let analyzed = scanner.analyze_plan().await.unwrap();
    assert!(analyzed.contains(fallback), "{analyzed}");
}

async fn scored_dataset(stable_row_ids: bool, appended: bool) -> Dataset {
    let rows = 0..128;
    let nullable = |row: i32| (row % 11 != 0).then_some(row);
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("tenant", DataType::Int32, false),
            Field::new("score", DataType::Int32, false),
            Field::new("payload", DataType::Int32, true),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(
                rows.clone().map(|row| if row < 24 { 7 } else { 9 }),
            )),
            Arc::new(Int32Array::from_iter_values(rows.clone())),
            Arc::new(Int32Array::from_iter(rows.map(nullable))),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 32,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(&["score"], IndexType::BTree, None, &btree(), false)
        .await
        .unwrap();
    dataset.delete("score = 3 OR score = 7").await.unwrap();
    if appended {
        let batch = batch.slice(0, 16);
        dataset
            .append(
                RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
                None,
            )
            .await
            .unwrap();
    }
    dataset
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DatasetShape {
    Indexed,
    StableRowIds,
    /// One fragment that the B-tree does not cover, whose rows repeat keys of the others.
    Appended,
}

#[rstest]
#[tokio::test]
async fn test_ordered_residual_across_dataset_shapes(
    #[values(None, Some("payload % 4 = 3"), Some("tenant = 7 AND payload % 4 = 1"))] filter: Option<
        &str,
    >,
    #[values(
        DatasetShape::Indexed,
        DatasetShape::StableRowIds,
        DatasetShape::Appended
    )]
    shape: DatasetShape,
    #[values(false, true)] descending: bool,
    #[values(None, Some(3))] limit: Option<i64>,
) {
    let dataset = scored_dataset(
        shape == DatasetShape::StableRowIds,
        shape == DatasetShape::Appended,
    )
    .await;
    let ordering = if descending {
        ColumnOrdering::desc_nulls_last("score".into())
    } else {
        ColumnOrdering::asc_nulls_first("score".into())
    };
    let mut scan = dataset.scan();
    scan.project(&["tenant", "score", "payload"]).unwrap();
    if let Some(filter) = filter {
        scan.filter(filter).unwrap();
    }
    scan.order_by(Some(vec![ordering]))
        .unwrap()
        .limit(limit, Some(2))
        .unwrap();
    let mut expected = scan.clone();
    expected
        .use_scalar_index(false)
        .ordered_index(OrderedIndexMode::Off);
    let ordered = limit.is_some() && shape != DatasetShape::StableRowIds;
    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(
        plan.contains("OrderedIndexScan"),
        ordered,
        "not served: {plan}"
    );
    assert_eq!(
        plan.contains("residual="),
        ordered && filter.is_some(),
        "{plan}"
    );
    // Rows with equal keys are equal in every projected column, so the comparison does
    // not depend on the order of ties.
    let actual = scan.try_into_batch().await.unwrap();
    if let Some(limit) = limit {
        assert_eq!(actual.num_rows(), limit as usize, "{plan}");
    }
    assert_eq!(actual, expected.try_into_batch().await.unwrap(), "{plan}");
}

// The scan projects neither the order column nor a column of the filter, and `id` tells
// which rows it returned.
#[rstest]
#[tokio::test]
async fn test_ordered_residual_after_an_index_search(
    #[values(false, true)] stable_row_ids: bool,
    #[values(None, Some("score >= 8 AND payload = 'keep'"))] filter: Option<&str>,
) {
    let batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("score", DataType::Int32, false),
            Field::new("payload", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(Int32Array::from_iter_values(
                (0..40).map(|score| score * 10),
            )),
            Arc::new(Int32Array::from_iter_values(0..40)),
            Arc::new(StringArray::from_iter_values(
                (0..40).map(|score| if score % 4 == 3 { "keep" } else { "drop" }),
            )),
        ],
    )
    .unwrap();
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(batch.clone())], batch.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: 13,
            enable_stable_row_ids: stable_row_ids,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(&["score"], IndexType::BTree, None, &btree(), false)
        .await
        .unwrap();
    let mut scan = dataset.scan();
    scan.project(&["id"])
        .unwrap()
        .order_by(Some(vec![ColumnOrdering::asc_nulls_first("score".into())]))
        .unwrap()
        .limit(Some(5), Some(1))
        .unwrap();
    if let Some(filter) = filter {
        scan.filter(filter).unwrap();
    }
    let plan = scan.explain_plan(false).await.unwrap();
    assert_eq!(
        plan.contains("OrderedIndexScan"),
        !stable_row_ids,
        "not served: {plan}"
    );
    if filter.is_some() && !stable_row_ids {
        assert!(
            plan.contains(r#"query=score >= 8, residual=payload = Utf8("keep")"#),
            "{plan}"
        );
    }
    // The second to sixth row in `score` order, of every row or of the rows to keep.
    let expected = match filter {
        None => [10, 20, 30, 40, 50],
        Some(_) => [150, 190, 230, 270, 310],
    };
    assert_eq!(
        ids(&scan.try_into_batch().await.unwrap()),
        expected,
        "{plan}"
    );
}

// The fragment the B-tree misses is read with the whole filter and merged into the walk
// in key order. The residual above the merge sees its rows a second time.
#[rstest]
#[case::half(
    "text = 'even'",
    |row: &Row| row.text == "even",
    Read::Ordered,
    (r#"fetch=40, residual=text = Utf8("even")"#, "TopK(fetch=40)")
)]
#[case::budget_trip(
    "id % 100 = 8",
    |row: &Row| row.id % 100 == 8,
    Read::FallsBack,
    ("fetch=40, residual=CAST(id AS Int64) % Int64(100) = Int64(8)", "TopK(fetch=40)")
)]
#[case::required_half(
    "text = 'even'",
    |row: &Row| row.text == "even",
    Read::Required,
    (r#"residual=text = Utf8("even")"#, "TopK(fetch=10)")
)]
#[case::required_selective(
    "id % 100 = 8",
    |row: &Row| row.id % 100 == 8,
    Read::Required,
    ("residual=CAST(id AS Int64) % Int64(100) = Int64(8)", "TopK(fetch=10)")
)]
#[tokio::test]
async fn test_ordered_residual_merges_unindexed_fragments(
    #[case] filter: &str,
    #[case] keep: Keep,
    #[case] read: Read,
    #[case] plan_has: (&str, &str),
    #[values(true, false)] ascending: bool,
) {
    // `ts_idx` covers fragments 0 and 2, so the rows with ids 100 to 199 are merged in.
    let dataset = segmented_dataset("memory://", &[&[0, 2]]).await;
    let (scan_suffix, unindexed_sort) = plan_has;
    let ordering = if ascending {
        ColumnOrdering::asc_nulls_first("ts".into())
    } else {
        ColumnOrdering::desc_nulls_last("ts".into())
    };
    let order = SortOptions {
        descending: !ascending,
        nulls_first: ascending,
    };
    let configure = |scanner: &mut Scanner| {
        scanner
            .project(&["id", "ts"])
            .unwrap()
            .filter(filter)
            .unwrap()
            .order_by(Some(vec![ordering.clone()]))
            .unwrap()
            .limit(Some(10), None)
            .unwrap();
    };
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    scanner.ordered_index(match read {
        Read::Required => OrderedIndexMode::Required,
        Read::Ordered | Read::FallsBack => OrderedIndexMode::Auto,
    });
    let plan = served_plan(&scanner).await;
    let scan_line = format!("OrderedIndexScan: index=ts_idx, order=[ts {order}], {scan_suffix}");
    let scan_at = plan
        .lines()
        .position(|line| line.trim() == scan_line)
        .unwrap_or_else(|| panic!("{plan}"));
    // The lines under the scan are the read of the fragment that the B-tree misses.
    let unindexed = plan.lines().skip(scan_at + 1).take(6).collect::<Vec<_>>();
    let (_, residual) = scan_suffix.split_once("residual=").unwrap();
    let whole_filter = format!("full_filter={residual}");
    assert!(
        unindexed
            .iter()
            .any(|line| line.contains("SortExec: ") && line.contains(unindexed_sort))
            && unindexed
                .iter()
                .any(|line| line.contains("num_fragments=1") && line.contains(&whole_filter)),
        "{plan}"
    );
    let analyzed = scanner.analyze_plan().await.unwrap();
    let fallback = match read {
        Read::Ordered => "ordered_fallback=false",
        Read::FallsBack => "ordered_fallback=true",
        Read::Required => "residual=",
    };
    assert!(analyzed.contains(fallback), "{analyzed}");
    assert_eq!(
        analyzed.contains("ordered_fallback"),
        read != Read::Required,
        "{analyzed}"
    );

    // Neither filter keeps a row with a NULL key, so no two rows tie.
    let expected = sorted_ids(live_rows(&dataset).await, keep, &ordering, 0, 10);
    let is_merged = |id: &i32| (100..200).contains(id);
    assert!(
        expected.iter().any(is_merged) && !expected.iter().all(is_merged),
        "{expected:?} holds rows of the fragment the B-tree misses and of the others"
    );
    assert_eq!(
        ids(&scanner.try_into_batch().await.unwrap()),
        expected,
        "{plan}"
    );
    let (_, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert_eq!(ids(&sorted_rows), expected);
}

// A zone map cannot answer a search exactly. `auto` keeps the sort, which asks the zone map.
// `required` applies the whole filter to each row and does not ask it. With `fast_search`
// the sort still reads only the fragments the zone map covers, and so does the read.
#[rstest]
#[tokio::test]
async fn test_ordered_residual_with_an_inexact_index_search(
    #[values(false, true)] fast_search: bool,
    #[values(true, false)] ascending: bool,
) {
    let indexed = rows(0..200);
    let mut dataset = Dataset::write(
        RecordBatchIterator::new([Ok(indexed.clone())], indexed.schema()),
        "memory://",
        Some(WriteParams {
            max_rows_per_file: FRAGMENT_ROWS,
            ..Default::default()
        }),
    )
    .await
    .unwrap();
    dataset
        .create_index(
            &["v"],
            IndexType::ZoneMap,
            Some("v_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();
    let appended = rows(200..ROWS);
    dataset
        .append(
            RecordBatchIterator::new([Ok(appended.clone())], appended.schema()),
            None,
        )
        .await
        .unwrap();
    dataset
        .create_index(
            &["ts"],
            IndexType::BTree,
            Some(INDEX.into()),
            &btree(),
            false,
        )
        .await
        .unwrap();
    let ordering = if ascending {
        ColumnOrdering::asc_nulls_first("ts".into())
    } else {
        ColumnOrdering::desc_nulls_last("ts".into())
    };
    let configure = |scanner: &mut Scanner| {
        scanner
            .project(&["id", "ts"])
            .unwrap()
            .filter("v >= 1000")
            .unwrap()
            .order_by(Some(vec![ordering.clone()]))
            .unwrap()
            .limit(Some(10), None)
            .unwrap();
        if fast_search {
            scanner.fast_search();
        }
    };
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert!(sorted_plan.contains("ScalarIndexQuery"), "{sorted_plan}");
    let reads_appended = ids(&sorted_rows).iter().any(|id| *id >= 200);
    assert_eq!(reads_appended, !fast_search, "{sorted_plan}");
    let (plan, rows) = scan(&dataset, &configure, OrderedIndexMode::Auto).await;
    assert_eq!(plan, sorted_plan);
    assert_eq!(rows, sorted_rows);

    let mut scanner = dataset.scan();
    configure(&mut scanner);
    assert_left_to_the_sort(&scanner).await;
    scanner.ordered_index(OrderedIndexMode::Required);
    let plan = served_plan(&scanner).await;
    assert!(
        plan.contains("residual=v >= Int64(1000)")
            && !plan.contains("filter=")
            && !plan.contains("ScalarIndexQuery"),
        "{plan}"
    );
    // The filter keeps no NULL key, so no two rows tie.
    assert_eq!(
        scanner.try_into_batch().await.unwrap(),
        sorted_rows,
        "{plan}"
    );
}

// With `fast_search`, the index of a row mask narrows the read to the fragments it covers,
// with a residual as without one.
#[rstest]
#[tokio::test]
async fn test_ordered_residual_beside_a_mask_honors_fast_search(
    #[values(false, true)] fast_search: bool,
    #[values(true, false)] ascending: bool,
) {
    // The bitmap index on `text` misses the last fragment, which holds the ids from 240 on.
    let dataset = partly_indexed_dataset(BTREE_ON_EVERY_FRAGMENT, &[0, 1, 2, 3]).await;
    let ordering = if ascending {
        ColumnOrdering::asc_nulls_first("ts".into())
    } else {
        ColumnOrdering::desc_nulls_last("ts".into())
    };
    let configure = |scanner: &mut Scanner| {
        scanner
            .project(&["id", "ts"])
            .unwrap()
            .filter("text = 'odd' AND v >= 1000")
            .unwrap()
            .order_by(Some(vec![ordering.clone()]))
            .unwrap()
            .limit(Some(10), None)
            .unwrap();
        if fast_search {
            scanner.fast_search();
        }
    };
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    let (plan, rows) = scan(&dataset, &configure, OrderedIndexMode::Auto).await;
    assert_eq!(plan, sorted_plan);
    assert_eq!(rows, sorted_rows);
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    assert_left_to_the_sort(&scanner).await;
    scanner.ordered_index(OrderedIndexMode::Required);
    let plan = served_plan(&scanner).await;
    assert!(
        plan.contains("filter=[text = ")
            && plan.contains("@text_idx(Bitmap), residual=v >= Int64(1000)"),
        "{plan}"
    );
    // The filter keeps no NULL key, so no two rows tie.
    let rows = scanner.try_into_batch().await.unwrap();
    assert_eq!(rows, sorted_rows, "{plan}");
    let reads_last_fragment = ids(&rows).iter().any(|id| *id >= 240);
    assert_eq!(reads_last_fragment, !fast_search, "{plan}");
}

/// A filter that no index answers is not narrowed by `fast_search`, so the
/// ordered read applies it to the rows of every fragment, the ones the
/// B-tree misses included.
#[rstest]
#[tokio::test]
async fn test_ordered_residual_reads_every_fragment_without_an_index_search(
    #[values(OrderedIndexMode::Auto, OrderedIndexMode::Required)] mode: OrderedIndexMode,
) {
    let dataset = partly_indexed_dataset(BTREE_ON_THREE_FRAGMENTS, &[0, 1, 2]).await;
    let configure = |scanner: &mut Scanner| {
        scanner
            .project(&["id", "ts"])
            .unwrap()
            .filter("v >= 1000")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::desc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10), None)
            .unwrap()
            .fast_search();
    };
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    scanner.ordered_index(mode);
    let plan = served_plan(&scanner).await;
    assert!(plan.contains("residual=v >= Int64(1000)"), "{plan}");
    // The filter keeps no NULL key, so no two rows tie.
    let rows = scanner.try_into_batch().await.unwrap();
    let (_, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert_eq!(rows, sorted_rows, "{plan}");
    let ids = ids(&rows);
    assert!(ids.iter().any(|id| *id >= 180), "{ids:?}");
}

// The residual keeps every row with a NULL key, and NULL keys sort first, so the limit cuts
// the group of NULL keys or ends just past it. Rows with equal keys come in any order.
#[rstest]
#[tokio::test]
async fn test_ordered_residual_keeps_null_keys(
    #[values(OrderedIndexMode::Auto, OrderedIndexMode::Required)] mode: OrderedIndexMode,
    #[values(5, 10)] limit: i64,
) {
    let dataset = Rows::Indexed.dataset().await;
    let configure = |scanner: &mut Scanner| {
        scanner
            .project(&["id", "ts"])
            .unwrap()
            .filter("text = 'odd'")
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_first("ts".into())]))
            .unwrap()
            .limit(Some(limit), None)
            .unwrap();
    };
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    scanner.ordered_index(mode);
    let plan = served_plan(&scanner).await;
    let analyzed = scanner.analyze_plan().await.unwrap();
    assert_eq!(
        analyzed.contains("ordered_fallback=false"),
        mode == OrderedIndexMode::Auto,
        "{analyzed}"
    );
    let rows = scanner.try_into_batch().await.unwrap();
    let (_, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert_eq!(&rows["ts"], &sorted_rows["ts"], "{plan}");
    // Seven live rows have a NULL key, and all of them have an odd id.
    let null_key_ids = [3, 83, 123, 163, 203, 243, 283];
    let nulls = rows["ts"].null_count();
    assert_eq!(nulls, null_key_ids.len().min(limit as usize), "{plan}");
    let row_ids = ids(&rows);
    let mut distinct = row_ids[..nulls].to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(
        distinct.len() == nulls && distinct.iter().all(|id| null_key_ids.contains(id)),
        "{row_ids:?}"
    );
    // The keys after the NULL group are distinct, so those rows are the sort's.
    assert_eq!(row_ids[nulls..], ids(&sorted_rows)[nulls..], "{plan}");
}

// The read looks for a row version column in the filter only. A scan that projects one and
// has no filter keeps the ordered read it plans without this feature.
#[tokio::test]
async fn test_ordered_read_keeps_a_row_version_projection() {
    let dataset = Rows::Indexed.dataset().await;
    let mut scanner = dataset.scan();
    order_by_ts(&mut scanner)
        .project(&["id", "_row_last_updated_at_version"])
        .unwrap();
    let plan = scanner.explain_plan(true).await.unwrap();
    assert!(
        plan.contains("OrderedIndexScan: index=ts_idx, order=[ts ASC NULLS LAST], fetch=10")
            && !plan.contains("declined")
            && !plan.contains("SortExec"),
        "{plan}"
    );
}

// A required read never asks a zone map, so an overlay newer than the zone map does not
// stop it, and the filter above the scan sees the overlay's value. With `fast_search` the
// read has to know which fragments the zone map covers, and then it declines as it does
// for a row mask.
#[tokio::test]
async fn test_ordered_residual_with_a_stale_inexact_index() {
    let mut dataset = Rows::Indexed.dataset().await;
    dataset
        .create_index(
            &["id"],
            IndexType::ZoneMap,
            Some("id_idx".into()),
            &ScalarIndexParams::for_builtin(BuiltinIndexType::ZoneMap),
            false,
        )
        .await
        .unwrap();
    // The row whose `ts` is 4 has the id 292. The overlay makes it match the filter.
    let dataset = overlay(dataset, "id", 4, -4).await;
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .project(&["id", "ts"])
            .unwrap()
            .filter("id < 100")
            .unwrap();
    };
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert!(sorted_plan.contains("ScalarIndexQuery"), "{sorted_plan}");
    assert!(ids(&sorted_rows).contains(&-4), "{sorted_rows:?}");
    let (plan, rows) = scan(&dataset, &configure, OrderedIndexMode::Auto).await;
    assert_eq!(plan, sorted_plan);
    assert_eq!(rows, sorted_rows);
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    assert_left_to_the_sort(&scanner).await;
    scanner.ordered_index(OrderedIndexMode::Required);
    let plan = served_plan(&scanner).await;
    assert!(plan.contains("residual=id < Int32(100)"), "{plan}");
    assert_eq!(
        scanner.try_into_batch().await.unwrap(),
        sorted_rows,
        "{plan}"
    );

    let expect = Expect::Sort {
        reason_prefix: "data overlay on filter `id < Int32(100)` is not one exact search of an \
                        index on column 'ts'",
    };
    assert_ordered_read(
        &dataset,
        |scanner: &mut Scanner| {
            configure(scanner);
            scanner.fast_search();
        },
        expect,
    )
    .await;
}

#[test]
fn test_ordered_residual_budget_saturates() {
    assert_eq!(super::super::residual_budget([0], usize::MAX), usize::MAX);
    // Only a 64-bit row count can overflow the sum of the rows.
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        super::super::residual_budget([usize::MAX, usize::MAX], 1),
        (u64::MAX / 1024) as usize
    );
}

const ABOVE_THE_THRESHOLD: &str = "limit 10001 exceeds non-covering ordered scan threshold 10000";
const ABOVE_ONE_BATCH: &str = "ordered_index=auto holds the page of a read with a residual, and \
                               offset plus limit 10001 exceeds the batch size 8192";

// Under `auto`, a limit above 10,000 keeps the sort when the read would take a column for
// every row the scan emits. A column the residual reads counts as a projected column does.
// The limit is also above the default batch size, 8,192. Where both rules decline the read,
// the threshold's reason prints.
#[rstest]
#[case::residual_on_another_column("v > 100", None, Some(ABOVE_THE_THRESHOLD))]
#[case::another_column_in_one_batch("v > 100", Some(16_384), Some(ABOVE_THE_THRESHOLD))]
#[case::residual_on_the_order_column("ts % 2 = 0", None, Some(ABOVE_ONE_BATCH))]
#[case::order_column_in_one_batch("ts % 2 = 0", Some(16_384), None)]
#[tokio::test]
async fn test_ordered_residual_with_a_limit_above_the_take_threshold(
    #[case] filter: &str,
    #[case] batch_size: Option<usize>,
    #[case] declined: Option<&str>,
) {
    let dataset = Rows::Indexed.dataset().await;
    let configure = |scanner: &mut Scanner| {
        scanner
            .project(&["ts"])
            .unwrap()
            .filter(filter)
            .unwrap()
            .order_by(Some(vec![ColumnOrdering::asc_nulls_last("ts".into())]))
            .unwrap()
            .limit(Some(10_001), None)
            .unwrap();
        if let Some(batch_size) = batch_size {
            scanner.batch_size(batch_size);
        }
    };
    let (sorted_plan, sorted_rows) = scan(&dataset, &configure, OrderedIndexMode::Off).await;
    assert!(sorted_rows.num_rows() > 0);
    let mut scanner = dataset.scan();
    configure(&mut scanner);
    let plan = scanner.explain_plan(false).await.unwrap();
    let verbose_plan = scanner.explain_plan(true).await.unwrap();
    if let Some(declined) = declined {
        assert_eq!(plan, sorted_plan);
        let declined = format!(
            "OrderedIndexScan declined: column 'ts' cannot be read in key order from an index \
             because {declined}"
        );
        assert_eq!(
            verbose_plan.lines().last().unwrap(),
            declined,
            "{verbose_plan}"
        );
    } else {
        assert!(
            plan.contains("OrderedIndexScan: index=ts_idx") && plan.contains("residual="),
            "{plan}"
        );
        assert!(!verbose_plan.contains("declined"), "{verbose_plan}");
    }
    // Neither filter keeps a row with a NULL key, so no two rows tie.
    assert_eq!(scanner.try_into_batch().await.unwrap(), sorted_rows);
    let (required_plan, required_rows) =
        scan(&dataset, &configure, OrderedIndexMode::Required).await;
    assert!(
        required_plan.contains("OrderedIndexScan: index=ts_idx")
            && required_plan.contains("residual="),
        "{required_plan}"
    );
    assert_eq!(required_rows, sorted_rows);
}

// The read would ask `id_idx` for the rows that `id < 100` selects. An overlay that is newer
// than the index changes an `id`, so the read declines before it asks.
#[tokio::test]
async fn test_ordered_decline_residual_beside_a_stale_index_search() {
    let dataset = overlay(Rows::IdIndexed.dataset().await, "id", 4, -4).await;
    let configure = |scanner: &mut Scanner| {
        order_by_ts(scanner)
            .filter("id < 100 AND text = 'even'")
            .unwrap();
    };
    let expect = Expect::Sort {
        reason_prefix: r#"data overlay on filter `id < Int32(100) AND text = Utf8("even")` is not one exact search of an index on column 'ts'"#,
    };
    assert_ordered_read(&dataset, configure, expect).await;
}
