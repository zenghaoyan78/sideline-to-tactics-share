// A camera move through the 3D replay of one clip, with the broadcast inset,
// rendered frame by frame from the built replay page (same renderer as the player).
//   NODE_PATH=.runtime/m3/qa/node_modules node experiments/camera_move.cjs \
//       .runtime/continuous DFL-full 60 300 out.mp4 [--aspect 21:9|16:9]
// The camera eases from a high wide view down and around towards the ball, which it
// follows loosely (positions smoothed over about a second).
const { chromium } = require("playwright-core");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { spawn, spawnSync } = require("node:child_process");
const { once } = require("node:events");

const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
const lerp = (a, b, t) => a + (b - a) * t;

async function main() {
    const args = process.argv.slice(2);
    const aspect = args.includes("--aspect") ? args[args.indexOf("--aspect") + 1] : "21:9";
    const [folder, clip, firstArg, countArg, out] = args.filter((a, i) => !a.startsWith("--") && args[i - 1] !== "--aspect");
    const first = +firstArg, count = +countArg;
    const spec = JSON.parse(fs.readFileSync(path.join(folder, clip, "input.json")));
    const browser = await chromium.launch({ executablePath: process.env.CHROME_BIN || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "camera-move-"));
    const raw = path.join(tmp, "3d.mp4");
    try {
        const page = await browser.newPage({ viewport: { width: 2000, height: 1400 }, deviceScaleFactor: +(process.env.DPR || 1.27) });
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        await page.goto(pathToFileURL(path.resolve(folder, "index.html")).href);
        await page.selectOption("#clip", clip);
        await page.waitForFunction(n => data?.name === n && vid.readyState >= 2 && !el("play").disabled, clip);
        await page.click("#only3d");
        await page.click("#orbit");
        await page.click("#smooth");
        if (await page.evaluate(() => trails)) await page.click("#trails");
        // Ball positions smoothed over about a second; gaps filled from the nearest seen frames.
        const path3 = await page.evaluate(([first, count]) => {
            const xy = data.frames.map(f => f.ball && f.ball.xy ? f.ball.xy : null);
            const filled = xy.map((p, i) => {
                if (p) return p;
                let a = i, b = i;
                while (a >= 0 && !xy[a]) a--;
                while (b < xy.length && !xy[b]) b++;
                if (a < 0 && b >= xy.length) return [overviewCenter.x, overviewCenter.y];
                if (a < 0) return xy[b];
                if (b >= xy.length) return xy[a];
                const t = (i - a) / (b - a);
                return [xy[a][0] + (xy[b][0] - xy[a][0]) * t, xy[a][1] + (xy[b][1] - xy[a][1]) * t];
            });
            const half = 25, out = [];
            for (let i = first; i < first + count; i++) {
                let sx = 0, sy = 0, n = 0;
                for (let j = Math.max(0, i - half); j <= Math.min(filled.length - 1, i + half); j++) { sx += filled[j][0]; sy += filled[j][1]; n++; }
                out.push([sx / n, sy / n]);
            }
            return { ball: out, start: [overviewCenter.x, overviewCenter.y] };
        }, [first, count]);
        await page.evaluate(() => choosePerson(null));
        const box = await page.locator("#pitch").boundingBox();
        const [aw, ah] = aspect.split(":").map(Number);
        const w = Math.floor(box.width / 2) * 2, h = Math.floor(Math.min(box.height, box.width * ah / aw) / 2) * 2;
        const region = { x: box.x, y: box.y + Math.floor((box.height - h) / 2), width: w, height: h };
        const encoder = spawn("ffmpeg", ["-v", "error", "-y", "-f", "image2pipe", "-framerate", String(spec.fps), "-i", "pipe:0",
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p", raw], { stdio: ["pipe", "ignore", "inherit"] });
        const done = once(encoder, "close");
        try {
            for (let k = 0; k < count; k++) {
                const t = ease(k / Math.max(1, count - 1));
                const follow = Math.min(1, k / (count * .35));
                const cam = {
                    az: lerp(-.18, .42, t), elevation: lerp(1.05, .4, t), zoom: lerp(1.0, 2.1, t),
                    cx: lerp(path3.start[0], path3.ball[k][0], .75 * ease(follow)),
                    cy: lerp(path3.start[1], path3.ball[k][1], .75 * ease(follow)),
                };
                await page.evaluate(async ([i, cam]) => {
                    await new Promise(resolve => { vid.addEventListener("seeked", resolve, { once: true }); seek(i); });
                    az = cam.az; elevation = cam.elevation; zoom = cam.zoom;
                    overviewCenter = V(cam.cx, cam.cy, .6);
                    refresh();
                    await new Promise(requestAnimationFrame);
                }, [first + k, cam]);
                const shot = await page.screenshot({ type: "jpeg", quality: 95, clip: region });
                if (!encoder.stdin.write(shot)) await once(encoder.stdin, "drain");
            }
        } finally {
            encoder.stdin.end();
        }
        if ((await done)[0] !== 0 || errors.length) throw Error("render failed " + errors.join(", "));
        // Broadcast inset, frame-exact, bottom right.
        const scale = +(process.env.DPR || 1.27), W = Math.round(w * scale / 2) * 2;
        const inset = Math.round(W * .3 / 2) * 2, margin = Math.round(W * .02);
        const r = spawnSync("ffmpeg", ["-v", "error", "-y", "-i", raw, "-i", path.join(folder, clip, "original.mp4"),
            "-filter_complex", `[1:v]trim=start_frame=${first}:end_frame=${first + count},setpts=PTS-STARTPTS,scale=${inset}:-2,pad=iw+6:ih+6:3:3:color=0x0E1726[p];[0:v][p]overlay=W-w-${margin}:H-h-${margin}`,
            "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out], { stdio: "inherit" });
        if (r.status !== 0) throw Error("compose failed");
        console.log(out, count, "frames", w + "x" + h);
    } finally {
        await browser.close();
        fs.rmSync(tmp, { recursive: true, force: true });
    }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
