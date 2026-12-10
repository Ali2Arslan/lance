// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Lance Authors

use std::any::Any;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use arrow_array::{RecordBatch, RecordBatchOptions};
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::error::{DataFusionError, Result as DataFusionResult};
use datafusion::execution::TaskContext;
use datafusion::execution::memory_pool::MemoryConsumer;
use datafusion::physical_expr::PhysicalExpr;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::metrics::{
    CustomMetricValue, ExecutionPlanMetricsSet, MetricBuilder, MetricValue, MetricsSet,
};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, ExecutionPlanProperties, PlanProperties,
    SendableRecordBatchStream,
};
use futures::{TryStreamExt, stream};
use lance_core::{Error, Result};

use super::utils::InstrumentedRecordBatchStreamAdapter;

#[derive(Debug)]
pub struct OrderedFallbackExec {
    ordered: Arc<dyn ExecutionPlan>,
    sorted: Arc<dyn ExecutionPlan>,
    limit: usize,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl OrderedFallbackExec {
    pub fn try_new(
        ordered: Arc<dyn ExecutionPlan>,
        sorted: Arc<dyn ExecutionPlan>,
        limit: usize,
    ) -> Result<Self> {
        if ordered.schema().fields() != sorted.schema().fields() {
            return Err(Error::internal(format!(
                "an ordered read falls back to a plan with its fields, but the ordered read \
                 returns {:?} and the sorted plan returns {:?}",
                ordered.schema().fields(),
                sorted.schema().fields()
            )));
        }
        let partitions =
            [&ordered, &sorted].map(|plan| plan.output_partitioning().partition_count());
        if partitions != [1, 1] {
            return Err(Error::internal(format!(
                "an ordered read and its fallback each return one partition, but they return \
                 {} and {}",
                partitions[0], partitions[1]
            )));
        }
        let properties = Arc::new(PlanProperties::new(
            sorted.equivalence_properties().clone(),
            sorted.output_partitioning().clone(),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self {
            ordered,
            sorted,
            limit,
            properties,
            metrics: ExecutionPlanMetricsSet::new(),
        })
    }
}

impl DisplayAs for OrderedFallbackExec {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "OrderedFallback: limit={}", self.limit)
            }
            DisplayFormatType::TreeRender => write!(f, "OrderedFallback\nlimit={}", self.limit),
        }
    }
}

impl ExecutionPlan for OrderedFallbackExec {
    fn name(&self) -> &str {
        "OrderedFallbackExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.ordered, &self.sorted]
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> DataFusionResult<TreeNodeRecursion>,
    ) -> DataFusionResult<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true, true]
    }

    fn benefits_from_input_partitioning(&self) -> Vec<bool> {
        vec![false, false]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DataFusionResult<Arc<dyn ExecutionPlan>> {
        let [ordered, sorted] = <[_; 2]>::try_from(children).map_err(|children| {
            DataFusionError::Internal(format!(
                "OrderedFallbackExec takes 2 children, but got {}",
                children.len()
            ))
        })?;
        Ok(Arc::new(Self::try_new(ordered, sorted, self.limit)?))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DataFusionResult<SendableRecordBatchStream> {
        let fell_back = Arc::new(FellBack::default());
        MetricBuilder::new(&self.metrics)
            .with_partition(partition)
            .build(MetricValue::Custom {
                name: "ordered_fallback".into(),
                value: fell_back.clone(),
            });
        let mut ordered = self.ordered.execute(partition, context.clone())?;
        let (sorted, limit, schema) = (self.sorted.clone(), self.limit, self.schema());
        let rows = stream::once(async move {
            // The node holds the ordered rows until the ordered plan ends, so it reserves
            // their size in the memory pool, as an estimate. A page that the pool refuses
            // is left to the sorted plan, which returns its rows as it reads them.
            let page = MemoryConsumer::new("OrderedFallbackExec").register(context.memory_pool());
            let mut batches = Vec::new();
            let mut fits = true;
            while fits && let Some(batch) = ordered.try_next().await? {
                fits = page.try_grow(batch.get_array_memory_size()).is_ok();
                batches.push(batch);
            }
            if !fits || batches.iter().map(RecordBatch::num_rows).sum::<usize>() < limit {
                // The sorted plan starts without this node's page in the pool.
                drop((ordered, batches, page));
                fell_back.0.store(true, Ordering::Relaxed);
                return sorted.execute(partition, context);
            }
            // The two plans agree on their fields and not always on the schema's metadata,
            // so the ordered rows take the sorted plan's schema as a whole.
            let batches = batches
                .into_iter()
                .map(|batch| {
                    let rows = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
                    let columns = batch.columns().to_vec();
                    Ok(RecordBatch::try_new_with_options(
                        schema.clone(),
                        columns,
                        &rows,
                    )?)
                })
                .collect::<DataFusionResult<Vec<_>>>()?;
            // The reservation covers the rows the node still holds.
            let batches = stream::unfold(
                (batches.into_iter(), page),
                |(mut batches, page)| async move {
                    let batch = batches.next()?;
                    page.shrink(batch.get_array_memory_size().min(page.size()));
                    Some((Ok(batch), (batches, page)))
                },
            );
            Ok(Box::pin(RecordBatchStreamAdapter::new(schema, batches))
                as SendableRecordBatchStream)
        })
        .try_flatten();
        Ok(Box::pin(InstrumentedRecordBatchStreamAdapter::new(
            self.schema(),
            rows,
            partition,
            &self.metrics,
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[derive(Debug, Default)]
struct FellBack(AtomicBool);

impl fmt::Display for FellBack {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0.load(Ordering::Relaxed))
    }
}

impl CustomMetricValue for FellBack {
    fn new_empty(&self) -> Arc<dyn CustomMetricValue> {
        Arc::new(Self::default())
    }

    fn aggregate(&self, other: Arc<dyn CustomMetricValue>) {
        let other_fell_back = other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other.0.load(Ordering::Relaxed));
        self.0.fetch_or(other_fell_back, Ordering::Relaxed);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn is_eq(&self, other: &Arc<dyn CustomMetricValue>) -> bool {
        other
            .as_any()
            .downcast_ref::<Self>()
            .is_some_and(|other| other.0.load(Ordering::Relaxed) == self.0.load(Ordering::Relaxed))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use arrow_array::{ArrayRef, Int32Array, cast::AsArray, types::Int32Type};
    use std::sync::atomic::AtomicUsize;

    use arrow_schema::{Schema, SchemaRef};
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::physical_plan::Partitioning;
    use datafusion::physical_plan::repartition::RepartitionExec;
    use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
    use datafusion::prelude::{col, lit};
    use rstest::rstest;

    use super::*;
    use crate::io::exec::LanceFilterExec;
    use crate::io::exec::testing::TestingExec;

    fn batch(column: &str, values: &[i32]) -> RecordBatch {
        let values = Arc::new(Int32Array::from(values.to_vec())) as ArrayRef;
        RecordBatch::try_from_iter([(column, values)]).unwrap()
    }

    fn rows(column: &str, values: &[i32]) -> Arc<dyn ExecutionPlan> {
        Arc::new(TestingExec::new(vec![batch(column, values)]))
    }

    /// A sorted plan that records what the pool holds when the plan starts.
    #[derive(Debug)]
    struct ReservedAtStart {
        rows: RecordBatch,
        reserved: Arc<AtomicUsize>,
    }

    impl PartitionStream for ReservedAtStart {
        fn schema(&self) -> &SchemaRef {
            self.rows.schema_ref()
        }

        fn execute(&self, context: Arc<TaskContext>) -> SendableRecordBatchStream {
            let reserved = context.memory_pool().reserved();
            self.reserved.store(reserved, Ordering::Relaxed);
            let rows = stream::iter([Ok(self.rows.clone())]);
            Box::pin(RecordBatchStreamAdapter::new(self.rows.schema(), rows))
        }
    }

    async fn run(
        plan: &OrderedFallbackExec,
        pool_bytes: Option<usize>,
    ) -> DataFusionResult<Vec<i32>> {
        let mut context = TaskContext::default();
        if let Some(pool_bytes) = pool_bytes {
            let runtime = RuntimeEnvBuilder::new().with_memory_limit(pool_bytes, 1.0);
            context = context.with_runtime(runtime.build_arc()?);
        }
        let batches = plan
            .execute(0, Arc::new(context))?
            .try_collect::<Vec<_>>()
            .await?;
        Ok(batches
            .iter()
            .flat_map(|batch| {
                batch
                    .column(0)
                    .as_primitive::<Int32Type>()
                    .values()
                    .to_vec()
            })
            .collect())
    }

    fn fell_back(plan: &OrderedFallbackExec) -> String {
        let metrics = plan.metrics().unwrap();
        let fell_back = metrics.iter().find_map(|metric| match metric.value() {
            MetricValue::Custom { name, value } if name == "ordered_fallback" => {
                Some(value.to_string())
            }
            _ => None,
        });
        fell_back.unwrap()
    }

    #[rstest]
    #[case::ordered_rows_reach_the_limit(3, None, &[1, 2, 3], "false")]
    #[case::ordered_rows_are_short(4, None, &[7, 8, 9, 10], "true")]
    #[case::ordered_rows_fit_the_pool(3, Some(1 << 20), &[1, 2, 3], "false")]
    #[case::ordered_rows_do_not_fit_the_pool(3, Some(1), &[7, 8, 9, 10], "true")]
    #[tokio::test]
    async fn test_ordered_fallback_returns_one_plan_s_rows(
        #[case] limit: usize,
        #[case] pool_bytes: Option<usize>,
        #[case] expected: &[i32],
        #[case] expected_fell_back: &str,
    ) {
        let (ordered, sorted) = (rows("x", &[1, 2, 3]), rows("x", &[7, 8, 9, 10]));
        let plan = OrderedFallbackExec::try_new(ordered, sorted, limit).unwrap();
        assert_eq!(run(&plan, pool_bytes).await.unwrap(), expected);
        assert_eq!(fell_back(&plan), expected_fell_back);
    }

    // The node's charge for a row ends when it hands the row on.
    #[tokio::test]
    async fn test_ordered_fallback_releases_the_rows_it_returns() {
        let ordered = TestingExec::new(vec![batch("x", &[1, 2]), batch("x", &[3, 4])]);
        let plan = OrderedFallbackExec::try_new(Arc::new(ordered), rows("x", &[7]), 4).unwrap();
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_limit(1 << 20, 1.0)
            .build_arc()
            .unwrap();
        let pool = runtime.memory_pool.clone();
        let context = Arc::new(TaskContext::default().with_runtime(runtime));
        let mut returned = plan.execute(0, context).unwrap();
        let first = returned.try_next().await.unwrap().unwrap();
        // The node still holds the second batch, and the pool exactly its charge.
        assert_eq!(first.num_rows(), 2);
        let second_charge = batch("x", &[3, 4]).get_array_memory_size();
        assert_eq!(pool.reserved(), second_charge);
        let second = returned.try_next().await.unwrap().unwrap();
        assert_eq!(second.num_rows(), 2);
        assert_eq!(pool.reserved(), 0);
        assert_eq!(fell_back(&plan), "false");
    }

    // A page that the pool refuses is out of the pool before the sorted plan starts.
    #[tokio::test]
    async fn test_ordered_fallback_frees_a_refused_page_before_it_sorts() {
        let ordered = TestingExec::new(vec![batch("x", &[1, 2]), batch("x", &[3, 4])]);
        let reserved = Arc::new(AtomicUsize::new(usize::MAX));
        let sorted = ReservedAtStart {
            rows: batch("x", &[7, 8, 9, 10]),
            reserved: reserved.clone(),
        };
        let schema = sorted.rows.schema();
        let sorted = vec![Arc::new(sorted) as Arc<dyn PartitionStream>];
        let sorted =
            StreamingTableExec::try_new(schema, sorted, None, vec![], false, None).unwrap();
        let plan = OrderedFallbackExec::try_new(Arc::new(ordered), Arc::new(sorted), 4).unwrap();
        // The pool holds the first ordered batch and refuses the second.
        let pool_bytes = batch("x", &[1, 2]).get_array_memory_size() * 3 / 2;
        assert_eq!(run(&plan, Some(pool_bytes)).await.unwrap(), [7, 8, 9, 10]);
        assert_eq!(fell_back(&plan), "true");
        assert_eq!(reserved.load(Ordering::Relaxed), 0);
    }

    #[tokio::test]
    async fn test_ordered_fallback_fails_when_the_ordered_plan_fails() {
        let divides_by_zero = (lit(1) / col("x")).eq(lit(1));
        let ordered = LanceFilterExec::try_new(divides_by_zero, rows("x", &[1, 0, 3])).unwrap();
        let plan = OrderedFallbackExec::try_new(Arc::new(ordered), rows("x", &[7]), 3).unwrap();
        let error = run(&plan, None).await.unwrap_err();
        assert!(error.to_string().contains("Divide by zero"), "{error}");
        assert_eq!(fell_back(&plan), "false");
    }

    #[test]
    fn test_ordered_fallback_rejects_plans_it_cannot_swap() {
        let error = OrderedFallbackExec::try_new(rows("x", &[1]), rows("y", &[1]), 1).unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error}");
        assert!(
            error
                .to_string()
                .contains("an ordered read falls back to a plan with its fields"),
            "{error}"
        );

        let two_partitions =
            RepartitionExec::try_new(rows("x", &[1]), Partitioning::RoundRobinBatch(2)).unwrap();
        let error =
            OrderedFallbackExec::try_new(rows("x", &[1]), Arc::new(two_partitions), 1).unwrap_err();
        assert!(matches!(error, Error::Internal { .. }), "{error}");
        assert!(
            error.to_string().contains("but they return 1 and 2"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn test_ordered_fallback_returns_the_sorted_plan_s_schema() {
        let with_metadata = |value: &str| {
            let metadata = HashMap::from([("side".to_string(), value.to_string())]);
            let fields = rows("x", &[1, 2]).schema().fields().clone();
            let schema = Arc::new(Schema::new_with_metadata(fields, metadata));
            let x = Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef;
            let batch = RecordBatch::try_new(schema, vec![x]).unwrap();
            Arc::new(TestingExec::new(vec![batch])) as Arc<dyn ExecutionPlan>
        };
        let (ordered, sorted) = (with_metadata("ordered"), with_metadata("sorted"));
        let plan = OrderedFallbackExec::try_new(ordered, sorted, 2).unwrap();
        let batches = plan
            .execute(0, Arc::new(TaskContext::default()))
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        assert_eq!(fell_back(&plan), "false");
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].schema().metadata()["side"], "sorted");
        assert_eq!(batches[0].num_rows(), 2);
    }
}
