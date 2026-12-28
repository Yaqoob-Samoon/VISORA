import { parse } from "csv-parse/sync";
import { Router } from "express";
import { readFile } from "node:fs/promises";
import path from "node:path";

import { pool } from "../database/pool.js";
import { env } from "../config/env.js";
import { AppError } from "../middleware/errors.js";
import { z } from "zod";

const router = Router();

const metricsDirectory = path.resolve(
  env.ML_ARTIFACTS_PATH,
  "metrics"
);

async function readReport(filename: string) {
  const content = await readFile(
    path.join(metricsDirectory, filename),
    "utf8"
  );

  return JSON.parse(content);
}

router.get("/models", async (_req, res) => {
  const result = await pool.query(`
    SELECT
      e.id,
      e.experiment_name,
      e.dataset,
      e.training_samples,
      e.validation_samples,
      e.test_samples,
      e.epochs,
      e.best_epoch,
      e.training_seconds,
      e.validation_metrics,
      e.test_metrics,
      e.hyperparameters,
      m.name,
      m.version,
      m.architecture,
      m.is_active,
      CASE WHEN m.name='visora-scene-mlp' AND m.version='3.0.0'
        THEN 'CLIP + DINOv2 (1,280 features)' ELSE encoder.architecture END AS encoder

    FROM experiments e

    JOIN model_versions m
      ON m.id = e.model_id

    LEFT JOIN model_versions encoder
      ON encoder.id = m.encoder_id

    ORDER BY
      (e.validation_metrics->>'macro_f1')::double precision DESC
  `);

  const models = result.rows;

  res.json({
    success: true,
    data: {
      total_models: models.length,

      total_epochs: models.reduce(
        (sum, model) => sum + Number(model.epochs),
        0
      ),

      total_training_seconds: models.reduce(
        (sum, model) => sum + Number(model.training_seconds),
        0
      ),

      active_model: models.find(
        model => model.is_active
      )?.architecture ?? null,

      models
    }
  });
});

router.get("/experiments/:id", async (req, res) => {
  const id = z.uuid().parse(req.params.id);

  const result = await pool.query(`
    SELECT
      e.id,
      e.experiment_name,
      e.dataset,
      e.epochs,
      e.best_epoch,
      e.training_seconds,
      e.hyperparameters,
      e.training_history,
      e.validation_metrics,
      e.test_metrics,
      m.architecture,
      m.version,
      m.is_active

    FROM experiments e

    JOIN model_versions m
      ON m.id = e.model_id

    WHERE e.id = $1
  `, [id]);

  if (!result.rows[0]) {
    throw new AppError(
      404,
      "EXPERIMENT_NOT_FOUND",
      "Experiment does not exist"
    );
  }

  res.json({
    success: true,
    data: result.rows[0]
  });
});

router.get("/dataset", async (_req, res) => {
  const [
    statistics,
    cleaning,
    validation,
    duplicates,
    quality,
    splits
  ] = await Promise.all([
    readReport("dataset_statistics_final.json"),
    readReport("cleaning_report_final.json"),
    readReport("independent_validation_final.json"),
    readReport("duplicate_audit_final.json"),
    readReport("embedding_quality_final.json"),
    readReport("split_report_final.json")
  ]);

  res.json({
    success: true,
    data: {
      statistics,
      cleaning,
      validation,
      duplicates,
      quality,
      splits
    }
  });
});


const originalClassSchema = z.object({
  class_id: z.string().regex(/^\d+$/),
  class_name: z.string().min(1),
  image_count: z.string().regex(/^\d+$/)
});

const splitClassSchema = z.object({
  class_id: z.string().regex(/^\d+$/),
  class_name: z.string().min(1),
  total: z.string().regex(/^\d+$/),
  train: z.string().regex(/^\d+$/),
  validation: z.string().regex(/^\d+$/),
  test: z.string().regex(/^\d+$/)
});

router.get("/dataset/classes", async (_req, res) => {
  const [originalCSV, splitCSV] = await Promise.all([
    readFile(
      path.join(metricsDirectory, "class_distribution_final.csv"),
      "utf8"
    ),
    readFile(
      path.join(metricsDirectory, "split_distribution_final.csv"),
      "utf8"
    )
  ]);

  const options = {
    columns: true,
    skip_empty_lines: true,
    trim: true,
    bom: true
  };

  const original = z.array(originalClassSchema).parse(
    parse(originalCSV, options)
  );
  const splits = z.array(splitClassSchema).parse(
    parse(splitCSV, options)
  );

  const originalMap = new Map(
    original.map(row => [Number(row.class_id), row])
  );

  const classes = splits.map(row => {
    const id = Number(row.class_id);
    const source = originalMap.get(id);

    if (!source || source.class_name !== row.class_name) {
      throw new Error("Dataset class mismatch");
    }

    const originalCount = Number(source.image_count);
    const total = Number(row.total);
    const train = Number(row.train);
    const validation = Number(row.validation);
    const test = Number(row.test);

    if (
      ![id, originalCount, total, train, validation, test]
        .every(value => Number.isSafeInteger(value) && value >= 0)
      || train + validation + test !== total
      || total > originalCount
      || originalCount === 0
    ) {
      throw new Error("Invalid class distribution");
    }

    return {
      class_id: id,
      class_name: row.class_name,
      original_count: originalCount,
      clean_count: total,
      removed_count: originalCount - total,
      training_count: train,
      validation_count: validation,
      testing_count: test,
      retention_percentage: (total / originalCount) * 100
    };
  });

  const ids = new Set(classes.map(item => item.class_id));

  if (
    classes.length !== 365 ||
    original.length !== 365 ||
    originalMap.size !== 365 ||
    ids.size !== 365 ||
    classes.some(item => item.class_id >= 365)
  ) {
    throw new Error("Unexpected dataset class coverage");
  }

  const summary = {
    total_classes: classes.length,
    original_images: classes.reduce(
      (sum, item) => sum + item.original_count, 0
    ),
    clean_images: classes.reduce(
      (sum, item) => sum + item.clean_count, 0
    ),
    removed_images: classes.reduce(
      (sum, item) => sum + item.removed_count, 0
    ),
    training_images: classes.reduce(
      (sum, item) => sum + item.training_count, 0
    ),
    validation_images: classes.reduce(
      (sum, item) => sum + item.validation_count, 0
    ),
    testing_images: classes.reduce(
      (sum, item) => sum + item.testing_count, 0
    ),
    minimum_class_size: Math.min(
      ...classes.map(item => item.clean_count)
    ),
    maximum_class_size: Math.max(
      ...classes.map(item => item.clean_count)
    )
  };

  const [cleaning, validation] = await Promise.all([
    readReport("cleaning_report_final.json"),
    readReport("independent_validation_final.json")
  ]);

  if (
    summary.original_images !== cleaning.source_rows ||
    summary.clean_images !== validation.total_samples ||
    summary.training_images !== validation.training_samples ||
    summary.validation_images !== validation.validation_samples ||
    summary.testing_images !== validation.testing_samples
  ) {
    throw new Error("Dataset reports do not agree");
  }

  res.json({
    success: true,
    data: {
      summary,
      classes
    }
  });
});

export default router;
