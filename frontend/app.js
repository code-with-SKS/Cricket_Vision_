const isAnalysisServer = location.port === "5000";

if (!isAnalysisServer) {
  const serverState = document.querySelector(".server-state");
  serverState.querySelector("span").textContent = "Open Flask at 127.0.0.1:5000";
  serverState.classList.add("server-not-ready");
}

async function readJsonResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    throw new Error("The analysis server did not return JSON. Run .\\.venv\\Scripts\\python.exe frontend\\app.py, then open http://127.0.0.1:5000/.");
  }

  let data;
  try {
    data = await response.json();
  } catch (_error) {
    throw new Error("The analysis server returned an incomplete response. Restart it and try again.");
  }

  if (!response.ok) throw new Error(data.error || "The analysis request failed.");
  return data;
}

document.querySelectorAll(".mode-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".mode-tab").forEach((item) => {
      const selected = item === tab;
      item.classList.toggle("is-active", selected);
      item.setAttribute("aria-selected", String(selected));
    });

    document.querySelectorAll(".analysis-panels .analysis-card").forEach((panel) => {
      panel.hidden = panel.id !== tab.dataset.panel;
    });
  });
});

document.querySelectorAll(".analysis-form").forEach((form) => {
  const input = form.querySelector('input[type="file"]');
  const button = form.querySelector("button[type='submit']");
  const card = form.closest(".analysis-card");
  const status = card.querySelector(".job-status");
  const progressBar = card.querySelector(".progress span");
  const result = card.querySelector(".result");
  const placeholder = card.querySelector(".result-placeholder");
  const video = result.querySelector("video");
  const download = result.querySelector(".download");
  const speedSelect = form.querySelector('select[name="slow_factor"]');
  const speedBadge = card.querySelector("[data-speed-badge]");
  const idleLabel = form.dataset.mode === "batting" ? "Analyse batting" : "Analyse bowling";

  speedSelect.addEventListener("change", () => {
    speedBadge.textContent = `${speedSelect.value}×`;
  });

  input.addEventListener("change", () => {
    button.disabled = !input.files.length;
    if (!input.files.length) return;

    status.textContent = input.files[0].name;
    result.hidden = true;
    placeholder.hidden = false;
    progressBar.style.width = "0%";
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!input.files.length) return;

    if (!isAnalysisServer) {
      status.textContent = "This page is running through Live Server. Run .\\.venv\\Scripts\\python.exe frontend\\app.py, then open http://127.0.0.1:5000/. The upload was not sent.";
      return;
    }

    button.disabled = true;
    button.classList.add("is-running");
    button.querySelector("span").textContent = "Starting analysis";
    status.textContent = "Uploading clip…";
    result.hidden = true;
    placeholder.hidden = false;
    progressBar.style.width = "6%";

    const payload = new FormData(form);
    payload.set("mode", form.dataset.mode);

    try {
      const start = await fetch("/pose-analyse", { method: "POST", body: payload });
      const job = await readJsonResponse(start);
      button.querySelector("span").textContent = "Analysing frames";

      while (true) {
        await new Promise((resolve) => setTimeout(resolve, 800));
        const response = await fetch(`/pose-progress/${encodeURIComponent(job.job_id)}?t=${Date.now()}`, { cache: "no-store" });
        const state = await readJsonResponse(response);
        status.textContent = state.message || "Tracking body movement…";
        progressBar.style.width = `${Math.max(6, Math.min(100, Number(state.percent) || 0))}%`;

        if (state.stage === "error") throw new Error(state.error || "Analysis failed.");
        if (state.stage === "done") {
          video.src = `${state.video}?v=${Date.now()}`;
          video.load();
          download.href = state.video;
          result.hidden = false;
          placeholder.hidden = true;
          progressBar.style.width = "100%";
          status.textContent = state.message || "Analysis complete.";
          break;
        }
      }
    } catch (error) {
      status.textContent = error.message;
      progressBar.style.width = "0%";
    } finally {
      button.disabled = !input.files.length;
      button.classList.remove("is-running");
      button.querySelector("span").textContent = idleLabel;
    }
  });
});
