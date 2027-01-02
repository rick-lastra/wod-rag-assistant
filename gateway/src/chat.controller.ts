import {
  BadRequestException,
  Body,
  Controller,
  Get,
  Headers,
  Post,
  ServiceUnavailableException,
} from "@nestjs/common";
import { randomUUID } from "node:crypto";

interface ChatBody {
  question?: string;
  language?: "es" | "en";
  model?: string;
  top_k?: number;
}

@Controller("api")
export class ChatController {
  private readonly fastApiUrl =
    process.env.FASTAPI_BASE_URL ?? "http://127.0.0.1:8000";

  @Get("health")
  async health(@Headers("x-request-id") requestId?: string) {
    const reqId = requestId ?? randomUUID();
    try {
      const res = await fetch(`${this.fastApiUrl}/health`, {
        headers: { "X-Request-ID": reqId },
      });
      const backend = await res.json();
      return { status: "ok", gateway: "nestjs", request_id: reqId, backend };
    } catch {
      throw new ServiceUnavailableException("FastAPI backend unavailable");
    }
  }

  @Post("chat")
  async chat(
    @Body() body: ChatBody,
    @Headers("x-request-id") requestId?: string,
  ) {
    if (!body?.question || body.question.trim().length < 2) {
      throw new BadRequestException("question must contain at least 2 characters");
    }
    const reqId = requestId ?? randomUUID();
    try {
      const res = await fetch(`${this.fastApiUrl}/v1/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Request-ID": reqId,
        },
        body: JSON.stringify(body),
      });
      return await res.json();
    } catch {
      throw new ServiceUnavailableException("FastAPI backend unavailable");
    }
  }
}