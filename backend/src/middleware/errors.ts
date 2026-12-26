import type {
  Request,
  Response,
  NextFunction
} from "express";
import { ZodError } from "zod";

export class AppError extends Error {
  constructor(
    public statusCode: number,
    public code: string,
    message: string
  ) {
    super(message);
    this.name = "AppError";
  }
}

export function notFound(
  _req: Request,
  _res: Response,
  next: NextFunction
) {
  next(new AppError(
    404,
    "ROUTE_NOT_FOUND",
    "Requested endpoint does not exist"
  ));
}

export function errorHandler(
  error: unknown,
  req: Request,
  res: Response,
  next: NextFunction
) {
  if (res.headersSent) {
    return next(error);
  }

  if (error instanceof AppError) {
    return res.status(error.statusCode).json({
      success: false,
      error: {
        code: error.code,
        message: error.message
      }
    });
  }

  if (error instanceof ZodError) {
    return res.status(400).json({
      success: false,
      error: {
        code: "VALIDATION_ERROR",
        message: "Invalid request data",
        details: error.issues
      }
    });
  }

  if (error instanceof Error && "type" in error) {
    if (error.type === "entity.parse.failed") {
      return res.status(400).json({
        success: false,
        error: {
          code: "INVALID_JSON",
          message: "Invalid JSON request"
        }
      });
    }

    if (error.type === "entity.too.large") {
      return res.status(413).json({
        success: false,
        error: {
          code: "PAYLOAD_TOO_LARGE",
          message: "Request exceeds allowed size"
        }
      });
    }
  }

  req.log.error({ err: error }, "Unhandled application error");

  return res.status(500).json({
    success: false,
    error: {
      code: "INTERNAL_ERROR",
      message: "An unexpected error occurred"
    }
  });
}
