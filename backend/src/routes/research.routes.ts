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
      encoder.architecture AS encoder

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

export default router;
