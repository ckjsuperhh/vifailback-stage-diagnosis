
import { createReadStream } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(fileURLToPath(import.meta.url));
const host = "127.0.0.1";
const port = 8787;
const report = "/output/vifailback-streaming-qwen3vl-4b-goal-full160/index.html";
const types = {
  html: "text/html; charset=utf-8",
  json: "application/json; charset=utf-8",
  csv: "text/csv; charset=utf-8",
  mp4: "video/mp4",
};

function parseRange(header, size) {
  const match = /^bytes=(\d*)-(\d*)$/.exec(header);
  if (!match || (!match[1] && !match[2]) || size === 0) return null;
  if (!match[1]) {
    const suffix = Number(match[2]);
    if (!Number.isSafeInteger(suffix) || suffix < 1) return null;
    return [Math.max(0, size - suffix), size - 1];
  }
  const start = Number(match[1]);
  const end = match[2] ? Number(match[2]) : size - 1;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start >= size || end < start) return null;
  return [start, Math.min(end, size - 1)];
}

async function serve(request, response) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    response.writeHead(405, { Allow: "GET, HEAD" }).end();
    return;
  }
  const pathname = request.url.split("?")[0];
  if (pathname === "/") {
    response.writeHead(302, { Location: report }).end();
    return;
  }
  // Only expose generated replay files and the public dataset's MP4 clips.
  const output = /^\/output\/vifailback-[a-z0-9-]+\/(?:index\.html|summary\.json|(?:comparison|results)\.csv)$/;
  const video = /^\/data\/vifailback-(?:balanced|expanded|five50|placement-holdout|placement-rest|paper60)\/[a-z0-9_]+\/episode_[0-9]+\.mp4$/;
  if (!output.test(pathname) && !video.test(pathname)) {
    response.writeHead(404).end();
    return;
  }

  const file = join(root, ...pathname.slice(1).split("/"));
  const info = await stat(file);
  if (!info.isFile()) {
    response.writeHead(404).end();
    return;
  }

  const headers = {
    "Content-Type": types[pathname.split(".").at(-1)],
    "Content-Length": info.size,
    "Accept-Ranges": "bytes",
    "Cache-Control": "no-cache",
  };
  let range;
  if (request.headers.range !== undefined) {
    range = parseRange(request.headers.range, info.size);
    if (!range) {
      response.writeHead(416, {
        "Accept-Ranges": "bytes", "Content-Range": "bytes */" + info.size,
      }).end();
      return;
    }
    const [start, end] = range;
    headers["Content-Range"] = "bytes " + start + "-" + end + "/" + info.size;
    headers["Content-Length"] = end - start + 1;
  }

  response.writeHead(range ? 206 : 200, headers);
  if (request.method === "HEAD") {
    response.end();
    return;
  }
  const stream = createReadStream(file, range ? { start: range[0], end: range[1] } : undefined);
  response.on("close", () => stream.destroy());
  stream.on("error", () => response.destroy());
  stream.pipe(response);
}

createServer((request, response) => {
  serve(request, response).catch(error => {
    if (response.headersSent) response.destroy();
    else response.writeHead(error.code === "ENOENT" ? 404 : 500).end();
  });
}).listen(port, host, () => {
  console.log("Replay available at http://" + host + ":" + port + report);
});

