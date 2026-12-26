import { Router } from "express";
import { z } from "zod";

import { semanticSearch } from "../services/search.service.js";
import { pool } from "../database/pool.js";

const router = Router();

const searchSchema = z.object({
  query: z.string()
    .trim()
    .min(2, "Enter at least two characters")
    .max(500, "Search query is too long"),

  limit: z.number()
    .int()
    .min(1)
    .max(50)
    .default(10),

  video_id: z.uuid().optional()
});

router.post("/", async (req, res) => {
  const input = searchSchema.parse(req.body);

  const result = await semanticSearch(
    input.query,
    input.limit,
    input.video_id
  );

  res.json({
    success: true,
    data: result
  });
});

router.get("/history", async (req, res) => {
  const limit = z.coerce.number()
    .int()
    .min(1)
    .max(100)
    .default(20)
    .parse(req.query.limit);

  const result = await pool.query(`
    SELECT
      h.id,
      h.query_text,
      h.video_id,
      h.result_count,
      h.execution_ms,
      h.created_at,
      v.title AS video_title
    FROM search_history h
    LEFT JOIN videos v ON h.video_id = v.id
    ORDER BY h.created_at DESC
    LIMIT $1
  `, [limit]);

  res.json({
    success: true,
    data: {
      history: result.rows
    }
  });
});

export default router;
