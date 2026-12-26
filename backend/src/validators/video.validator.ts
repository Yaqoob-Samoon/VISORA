import { z } from "zod";

export const uploadVideoSchema = z.object({
  title: z.string()
    .trim()
    .min(1, "Title cannot be empty")
    .max(200, "Title cannot exceed 200 characters")
    .optional()
});

export const videoIdSchema = z.object({
  id: z.uuid()
});

export const videoListSchema = z.object({
  page: z.coerce.number().int().positive().default(1),
  limit: z.coerce.number().int().min(1).max(100).default(12),
  search: z.string().trim().max(200).optional()
});
