"""Read-only browser viewer for live frames and recorded Reality Check episodes."""

import argparse
from pathlib import Path
import re

VIDEO_NAME = re.compile(r"[a-z0-9_]+-seed-[0-9]+-[0-9a-f]{32}")

PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reality Check · Episode viewer</title>
<style>
  body { margin: 0; padding: 32px 20px; color: #f4f5f8; background: #121620;
         font: 16px/1.5 system-ui, sans-serif; }
  main { width: min(100%, 960px); margin: auto; }
  h1 { font-size: clamp(1.6rem, 5vw, 2.4rem); margin: 0 0 .3em; }
  h2 { margin-bottom: .4em; }
  p { color: #b9c5d8; }
  img, video { display: block; width: 100%; border-radius: 8px; background: #202838; }
  [hidden] { display: none; }
  label { display: block; margin-bottom: .4em; }
  select { padding: .45em; margin-bottom: 1em; max-width: 100%; font: inherit; }
</style>
<main>
  <h1>Reality Check · Episode viewer</h1>
  <p>MuJoCo camera feeds from the team's simulator runs.</p>
  <section>
    <h2>Latest frame</h2>
    <p id="live-message" role="status">Waiting for a run to publish a frame.</p>
    <img id="latest" alt="Latest camera views with task, seed, step and score" hidden>
  </section>
  <section>
    <h2>Recordings</h2>
    <p id="archive-message">No recordings yet.</p>
    <div id="archive" hidden>
      <label for="episodes">Episode</label>
      <select id="episodes"></select>
      <video id="recording" controls playsinline preload="metadata">
        Your browser does not support embedded MP4 playback.
      </video>
    </div>
  </section>
</main>
<script>
const element = (id) => document.getElementById(id);
const latest = element("latest"), list = element("episodes"), video = element("recording");
let seenFrame, seenList;
function showSelection() {
  video.src = "videos/" + encodeURIComponent(list.value) + ".mp4";
}
list.addEventListener("change", showSelection);
async function refresh() {
  try {
    const response = await fetch("index.json", {cache: "no-store"});
    if (!response.ok) throw new Error("Cannot load the episode list");
    const data = await response.json();
    if (data.latest && data.latest !== seenFrame) {
      latest.onload = () => {
        latest.hidden = false;
        element("live-message").hidden = true;
      };
      latest.onerror = () => { seenFrame = null; };
      latest.src = "latest.jpg?v=" + data.latest;
      seenFrame = data.latest;
    } else if (data.latest && !latest.hidden) {
      element("live-message").hidden = true;
    }
    if (data.videos.length && seenList !== data.videos.join(",")) {
      const previous = list.value;
      list.replaceChildren(...data.videos.map((name) => {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = name.replace(/-([0-9a-f]{8})[0-9a-f]{24}$/, " · $1");
        return option;
      }));
      if (data.videos.includes(previous)) list.value = previous;
      else showSelection();
      element("archive").hidden = false;
      element("archive-message").hidden = true;
      seenList = data.videos.join(",");
    }
  } catch (error) {
    element("live-message").textContent = "Can't reach the viewer. Retrying…";
    element("live-message").hidden = false;
  } finally {
    setTimeout(refresh, 1500);
  }
}
refresh();
</script>
</html>
"""


def create_viewer(directory, reload=lambda: None):
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, HTMLResponse

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/", response_class=HTMLResponse)
    def page():
        return PAGE

    @app.get("/index.json")
    def index():
        reload()
        latest = directory / "latest.jpg"
        files = [path for path in directory.glob("*.mp4") if VIDEO_NAME.fullmatch(path.stem)]
        files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        return {"latest": str(latest.stat().st_mtime_ns) if latest.is_file() else None,
                "videos": [path.stem for path in files]}

    @app.get("/latest.jpg")
    def frame():
        reload()
        path = directory / "latest.jpg"
        if not path.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/videos/{name}.mp4")
    def video(name: str):
        if not VIDEO_NAME.fullmatch(name):
            raise HTTPException(status_code=404)
        reload()
        path = directory / f"{name}.mp4"
        if not path.is_file():
            raise HTTPException(status_code=404)
        return FileResponse(path, media_type="video/mp4")

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    uvicorn.run(create_viewer(args.video_dir), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
