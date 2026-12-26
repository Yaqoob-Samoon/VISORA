import "dotenv/config";
import { z } from "zod";

const envSchema = z.object({
  NODE_ENV: z.enum([
    "development",
    "production",
    "test"
  ]).default("development"),

  PORT: z.coerce.number().int().min(1).max(65535),

  FRONTEND_URL: z.url(),

  PGHOST: z.string().min(1),
  PGPORT: z.coerce.number().int().positive(),
  PGDATABASE: z.string().min(1),
  PGUSER: z.string().min(1),
  PGPASSWORD: z.string().optional(),

  PYTHON_PATH: z.string().min(1),
  ML_ARTIFACTS_PATH: z.string().min(1),
  VIDEO_STORAGE_PATH: z.string().min(1),
  THUMBNAIL_STORAGE_PATH: z.string().min(1)
});

export const env = envSchema.parse(process.env);
