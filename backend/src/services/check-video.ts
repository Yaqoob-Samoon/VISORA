import {
  extractMetadata,
  generateThumbnail
} from "./ffmpeg.service.js";

const video = "../storage/test/sample.mp4";

console.log("========================================");
console.log("VISORA - VIDEO PROCESSING VERIFICATION");
console.log("========================================");

const metadata = await extractMetadata(video);

console.table(metadata);

const thumbnail = await generateThumbnail(
  video,
  metadata.durationMs
);

console.log("Thumbnail generated:", thumbnail);
console.log("VIDEO PROCESSING TEST PASSED");
