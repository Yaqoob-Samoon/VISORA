import type { Request, Response } from "express";

import { getVideoAnalysis } from "../repositories/analysis.repository.js";
import { videoIdSchema } from "../validators/video.validator.js";
import { AppError } from "../middleware/errors.js";

export async function getAnalysis(
  req: Request,
  res: Response
) {
  const { id } = videoIdSchema.parse(req.params);

  const analysis = await getVideoAnalysis(id);

  if (!analysis) {
    throw new AppError(
      404,
      "VIDEO_NOT_FOUND",
      "Video does not exist"
    );
  }

  res.json({
    success: true,
    data: analysis
  });
}
