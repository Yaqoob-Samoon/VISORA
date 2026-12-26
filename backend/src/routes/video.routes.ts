import { Router } from "express";

import { uploadVideo } from "../middleware/upload.js";
import { uploadVideoController } from "../controllers/video.controller.js";

const router = Router();

router.post("/", uploadVideo, uploadVideoController);

export default router;
