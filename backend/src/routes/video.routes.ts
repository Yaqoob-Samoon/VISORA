import { getAnalysis } from "../controllers/analysis.controller.js";
import { Router } from "express";

import { uploadVideo } from "../middleware/upload.js";

import {
  uploadVideoController
} from "../controllers/video.controller.js";

import {
  getVideos,
  getVideo,
  getVideoStatus,
  getThumbnail,
  streamVideo
} from "../controllers/library.controller.js";

const router = Router();

router.post("/", uploadVideo, uploadVideoController);

router.get("/", getVideos);

router.get("/:id/status", getVideoStatus);

router.get("/:id/thumbnail", getThumbnail);

router.get("/:id/stream", streamVideo);

router.get("/:id/analysis", getAnalysis);

router.get("/:id", getVideo);

export default router;
