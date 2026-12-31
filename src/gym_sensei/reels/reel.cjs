// Reel capture: one browser, one FFmpeg. Seeks the paused timeline per frame, so slow frames never drift.
const fs = require("node:fs");
const { spawn } = require("node:child_process");
const { once } = require("node:events");

async function render(config) {
  const { width, height, fps, page: url, executablePath, puppeteer, ffmpeg, preset, threads, gpu, only } = config;
  const { launch } = await import(require("node:url").pathToFileURL(require.resolve(puppeteer)).href);
  const graphics = gpu ? ["--use-angle=d3d11", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"] : ["--disable-gpu"];
  const browser = await launch({
    executablePath,
    headless: true,
    args: [...graphics, "--allow-file-access-from-files", "--disable-background-networking", "--disable-extensions",
      "--font-render-hinting=none"],
  });
  let encoder;
  try {
    const page = await browser.newPage();
    await page.setViewport({ width, height, deviceScaleFactor: 1 });
    page.on("pageerror", (e) => console.error("page:", e.message));
    await page.goto(url, { waitUntil: "load" });
    await page.waitForFunction(() => window.reelReady === true || window.reelError, { timeout: 60000 });
    const err = await page.evaluate(() => window.reelError || null);
    if (err) throw Error(err);
    const renderer = await page.evaluate(() => {
      const gl = document.createElement("canvas").getContext("webgl2");
      const info = gl && gl.getExtension("WEBGL_debug_renderer_info");
      return gl ? String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER)) : "none";
    });
    fs.writeFileSync("graphics.txt", renderer);
    const client = await page.createCDPSession();
    const shot = async (t) => {
      await page.evaluate((x) => window.seekReel(x), t);
      return (await client.send("Page.captureScreenshot", { format: "jpeg", quality: 96, optimizeForSpeed: true })).data;
    };
    if (only && only.length) {
      for (const [i, t] of only.entries()) fs.writeFileSync(`frame_${String(i).padStart(2, "0")}.jpg`, Buffer.from(await shot(t), "base64"));
      return;
    }
    const duration = await page.evaluate(() => window.reelDuration);
    encoder = spawn(ffmpeg, ["-nostdin", "-hide_banner", "-v", "error", "-y", "-f", "image2pipe", "-framerate", String(fps),
      "-c:v", "mjpeg", "-threads", "1", "-i", "pipe:0", "-i", "mix.wav",
      "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p",
      "-c:v", "libx264", "-preset", preset, "-threads", String(threads), "-filter_threads", "1",
      "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
      "-crf", "18", "-profile:v", "high", "-g", String(fps * 2), "-bf", "2",
      "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", "-shortest", "-movflags", "+faststart", "clip.mp4"],
    { windowsHide: true, stdio: ["pipe", "ignore", "inherit"] });
    const closed = once(encoder, "close");
    let pipeError;
    encoder.stdin.on("error", (e) => { pipeError = e; });
    const frames = Math.round(duration * fps);
    const started = Date.now();
    for (let i = 0; i < frames; i++) {
      if (pipeError || encoder.exitCode !== null) throw Error("Video encoder stopped during capture");
      if (!encoder.stdin.write(Buffer.from(await shot(i / fps), "base64"))) await once(encoder.stdin, "drain");
      if (i % 15 === 0) {
        const line = `${i}/${frames} ${((Date.now() - started) / 1000).toFixed(1)}s`;
        fs.writeFileSync("progress.txt", line);
        fs.appendFileSync("progress.log", line + "\n");
      }
    }
    encoder.stdin.end();
    if ((await closed)[0] !== 0) throw Error("Video encoding failed");
    const fin = `${frames}/${frames} ${((Date.now() - started) / 1000).toFixed(1)}s done`;
    fs.writeFileSync("progress.txt", fin);
    fs.appendFileSync("progress.log", fin + "\n");
  } finally {
    if (encoder && encoder.exitCode === null) encoder.kill();
    await browser.close();
  }
}
render(JSON.parse(fs.readFileSync("render.json", "utf8"))).catch((e) => {
  console.error(e.message);
  process.exitCode = 1;
});
