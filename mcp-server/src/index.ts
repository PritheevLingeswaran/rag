import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { createMcpExpressApp } from "@modelcontextprotocol/sdk/server/express.js";
import { isInitializeRequest } from "@modelcontextprotocol/sdk/types.js";
import { randomUUID, timingSafeEqual, createHash } from "node:crypto";
import { z } from "zod";
import axios from "axios";

// Constants
const API_BASE_URL = process.env.API_BASE_URL || "http://localhost:8080/api/v1";
// Credential for a backend in multi-user mode: a personal API token
// (srg_..., created under /auth/tokens) or a service key. The token's user
// sees only their own workspaces and documents.
const SMARTRAG_API_TOKEN = process.env.SMARTRAG_API_TOKEN || "";
// Shared secret clients must send (Authorization: Bearer ...) when the MCP
// server runs over HTTP; without it anyone reaching the port acts as the
// token's user.
const MCP_HTTP_TOKEN = process.env.MCP_HTTP_TOKEN || "";

const api = axios.create({
  timeout: 120_000,
  headers: SMARTRAG_API_TOKEN ? { Authorization: `Bearer ${SMARTRAG_API_TOKEN}` } : {},
});

function sameSecret(a: string, b: string): boolean {
  // Compare digests so length differences do not leak through timing.
  const da = createHash("sha256").update(a).digest();
  const db = createHash("sha256").update(b).digest();
  return timingSafeEqual(da, db);
}

// One per client: a server can talk over one connection only
function createServer(): McpServer {
  const server = new McpServer({
    name: "smart-rag-mcp-server",
    version: "1.0.0",
  });

  // Tools Registration
  server.registerTool(
    "get_workspace_list",
    {
      description: "Retrieve a complete list of all active workspaces (knowledge bases) available in smart-rag. Use this to find the correct `workspace_id` needed for querying documents or understanding the available context domains.",
    },
    async () => {
      try {
        const response = await api.get(`${API_BASE_URL}/workspaces`);
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(response.data, null, 2),
            },
          ],
        };
      } catch (error: any) {
        return {
          content: [
            {
              type: "text",
              text: `Failed to fetch workspaces: ${error.response?.data?.detail || error.message}`,
            },
          ],
          isError: true,
        };
      }
    }
  );

  server.registerTool(
    "get_document_by_id",
    {
      description: "Fetch the full metadata and processing state of a specific indexed document using its unique `document_id`. Use this when you need to know a document's status, filename, source, or parsing results.",
      inputSchema: {
        document_id: z.number().describe("The ID of the document to retrieve."),
      },
    },
    async ({ document_id }) => {
      try {
        const response = await api.get(`${API_BASE_URL}/documents/${document_id}/markdown`);
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(response.data, null, 2),
            },
          ],
        };
      } catch (error: any) {
        return {
          content: [
            {
              type: "text",
              text: `Failed to fetch document ${document_id}: ${error.response?.data?.detail || error.message
                }`,
            },
          ],
          isError: true,
        };
      }
    }
  );

  server.registerTool(
    "query",
    {
      description: "Perform a semantic or hybrid search against the Vector Database for a given `workspace_id`. Use this tool to reliably find relevant context or exact answers to user questions from the indexed knowledge base.",
      inputSchema: {
        workspace_id: z.number().describe("The ID of the workspace to query. (Find this using get_workspace_list)"),
        question: z.string().describe("The search query or question to send to the vector database."),
        top_k: z.number().optional().describe("Number of context chunks to retrieve (default: 5). Increase this if more context is needed."),
        mode: z.string().optional().describe("Search mode: 'hybrid' (default, recommended), 'vector_only', 'naive', 'local', 'global'"),
      },
    },
    async ({ workspace_id, question, top_k = 5, mode = "hybrid" }) => {
      try {
        const payload = {
          question,
          top_k,
          mode,
        };
        const response = await api.post(`${API_BASE_URL}/rag/query/${workspace_id}`, payload);
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(response.data, null, 2),
            },
          ],
        };
      } catch (error: any) {
        return {
          content: [
            {
              type: "text",
              text: `Query failed for workspace ${workspace_id}: ${error.response?.data?.detail || error.message
                }`,
            },
          ],
          isError: true,
        };
      }
    }
  );

  server.registerTool(
    "get_chunks",
    {
      description: "Retrieve the raw text chunks that were extracted from a specific document during ingestion. Use this when you have a `document_id` and need to read the actual extracted text contents of that document in manageable sequences.",
      inputSchema: {
        document_id: z.number().describe("The ID of the document to get chunks for."),
      },
    },
    async ({ document_id }) => {
      try {
        const response = await api.get(`${API_BASE_URL}/rag/chunks/${document_id}`);
        return {
          content: [
            {
              type: "text",
              text: JSON.stringify(response.data, null, 2),
            },
          ],
        };
      } catch (error: any) {
        return {
          content: [
            {
              type: "text",
              text: `Failed to fetch chunks for document ${document_id}: ${error.response?.data?.detail || error.message
                }`,
            },
          ],
          isError: true,
        };
      }
    }
  );

  return server;
}

// Run Server
async function main() {
  const transportType = process.env.TRANSPORT === "http" ? "http" : "stdio";

  if (transportType === "http") {
    const app = createMcpExpressApp();
    const port = process.env.PORT || 8000;

    // Store active transports
    const transports: Record<string, StreamableHTTPServerTransport> = {};

    if (!MCP_HTTP_TOKEN) {
      console.warn("MCP_HTTP_TOKEN is not set: the HTTP endpoint accepts unauthenticated clients");
    }

    // Single endpoint /mcp handles GET, POST, DELETE requests
    app.all("/mcp", async (req, res) => {
      if (MCP_HTTP_TOKEN) {
        const header = String(req.headers["authorization"] || "");
        const presented = header.startsWith("Bearer ") ? header.slice(7) : "";
        if (!presented || !sameSecret(presented, MCP_HTTP_TOKEN)) {
          res.status(401).json({ jsonrpc: "2.0", error: { code: -32001, message: "Unauthorized" }, id: null });
          return;
        }
      }
      try {
        const sessionId = req.headers["mcp-session-id"] as string;
        let transport: StreamableHTTPServerTransport | undefined;

        if (sessionId && transports[sessionId]) {
          transport = transports[sessionId];
        } else if (!sessionId && req.method === "POST" && isInitializeRequest(req.body)) {
          transport = new StreamableHTTPServerTransport({
            sessionIdGenerator: () => randomUUID(),
            onsessioninitialized: (newSessionId) => {
              transports[newSessionId] = transport!;
            }
          });

          transport.onclose = () => {
            const sid = transport?.sessionId;
            if (sid && transports[sid]) {
              delete transports[sid];
            }
          };

          await createServer().connect(transport);
        } else if (sessionId) {
          // After a restart: 404 tells the client to start a new session
          res.status(404).json({ jsonrpc: "2.0", error: { code: -32001, message: "Session not found" }, id: null });
          return;
        } else {
          res.status(400).json({
            jsonrpc: "2.0",
            error: {
              code: -32000,
              message: "Bad Request: No valid session ID and not an initialization request",
            },
            id: null
          });
          return;
        }

        await transport.handleRequest(req as any, res as any, req.body);
      } catch (error) {
        if (!res.headersSent) {
          res.status(500).json({
            jsonrpc: "2.0",
            error: {
              code: -32603,
              message: "Internal server error"
            },
            id: null
          });
        }
      }
    });

    app.listen(port, () => {
      console.log(`smart-rag MCP server running on Streamable HTTP at http://localhost:${port}/mcp`);
    });

    // Cleanup handlers
    for (const signal of ["SIGINT", "SIGTERM"] as const) {
      process.on(signal, async () => {
        for (const sid in transports) {
          await transports[sid].close();
        }
        process.exit(0);
      });
    }
  } else {
    const transport = new StdioServerTransport();
    await createServer().connect(transport);
    console.error("smart-rag MCP server running on stdio");
  }
}

main().catch((error) => {
  console.error("Server error:", error);
  process.exit(1);
});

