(() => {
  const CAMERAS = ["Cam_01_Classroom", "Cam_02_Corridor", "Cam_03_Elevator"];
  const REFRESH_INTERVAL_MS = 3000;

  let autoRefresh = true;
  let refreshTimer = null;
  let allAttendanceLogs = [];
  let filteredAttendanceLogs = [];
  let allLiveLocations = [];
  let latestStudents = [];

  const el = {
    pgPill: document.getElementById("health-postgres"),
    qdrantPill: document.getElementById("health-qdrant"),
    redisPill: document.getElementById("health-redis"),
    toggleRefreshBtn: document.getElementById("toggle-refresh-btn"),
    runDemoBtn: document.getElementById("run-demo-btn"),
    demoBanner: document.getElementById("demo-banner"),
    demoBannerText: document.getElementById("demo-banner-text"),
    lastSyncText: document.getElementById("last-sync-text"),
    kpiActive: document.getElementById("kpi-active"),
    kpiStudents: document.getElementById("kpi-students"),
    kpiAttendance: document.getElementById("kpi-attendance"),
    kpiUnassociated: document.getElementById("kpi-unassociated"),
    topologyTimestamp: document.getElementById("topology-timestamp"),
    trajSelect: document.getElementById("trajectory-select"),
    trajInput: document.getElementById("trajectory-input"),
    traceBtn: document.getElementById("trace-btn"),
    trajOutput: document.getElementById("trajectory-output"),
    chatLog: document.getElementById("chat-log"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    namedOnlyToggle: document.getElementById("named-only-toggle"),
    presenceCounts: document.getElementById("presence-counts"),
    presenceList: document.getElementById("presence-list"),
    attendanceFilter: document.getElementById("attendance-filter"),
    attendanceTbody: document.getElementById("attendance-tbody"),
    exportCsvBtn: document.getElementById("export-csv-btn"),
  };

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  function formatIsoTimestamp(isoStr) {
    if (!isoStr) return "--";
    const dt = new Date(isoStr);
    if (Number.isNaN(dt.getTime())) return isoStr;
    return dt.toLocaleString("en-IN", {
      hour12: true,
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  function formatEpochTimestamp(epochSec) {
    if (epochSec == null) return "--";
    const dt = new Date(Number(epochSec) * 1000);
    if (Number.isNaN(dt.getTime())) return String(epochSec);
    return dt.toLocaleTimeString("en-IN", {
      hour12: true,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  }

  async function fetchJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const err = new Error(data.detail || `HTTP ${resp.status}`);
      err.status = resp.status;
      err.data = data;
      throw err;
    }
    return data;
  }

  function updateHealthPill(node, label, statusText) {
    const healthy = statusText === "healthy";
    node.className = `pill ${healthy ? "pill-ok" : "pill-err"}`;
    node.innerHTML = `<span class="pill-dot"></span>${escapeHtml(label)}`;
    node.title = statusText || "unknown";
  }

  function renderHealth(healthData) {
    const components = (healthData && healthData.components) || {};
    updateHealthPill(el.pgPill, "Postgres", components.postgres);
    updateHealthPill(el.qdrantPill, "Qdrant", components.qdrant);
    updateHealthPill(el.redisPill, "Redis", components.redis);
  }

  function renderTopology(locations) {
    const byCamera = {
      Cam_01_Classroom: [],
      Cam_02_Corridor: [],
      Cam_03_Elevator: [],
    };

    for (const loc of locations) {
      const cam = loc.last_known_location === "Cam_03_Cafeteria" ? "Cam_03_Elevator" : loc.last_known_location;
      if (byCamera[cam]) {
        byCamera[cam].push(loc.student_name);
      }
    }

    for (const cam of CAMERAS) {
      const people = byCamera[cam] || [];
      const groupNode = document.getElementById(`node-${cam}`);
      const countNode = document.getElementById(`count-${cam}`);
      if (groupNode) {
        groupNode.classList.toggle("cam-node-active", people.length > 0);
      }
      if (countNode) {
        countNode.textContent = String(people.length);
      }

      for (let slot = 1; slot <= 3; slot += 1) {
        const occNode = document.getElementById(`occ-${cam}-${slot}`);
        if (!occNode) continue;
        if (people.length === 0) {
          occNode.textContent = slot === 1 ? "Idle" : "";
        } else if (slot === 3 && people.length > 3) {
          occNode.textContent = `+${people.length - 2} more`;
        } else {
          occNode.textContent = people[slot - 1] ? `• ${people[slot - 1]}` : "";
        }
      }
    }

    el.topologyTimestamp.textContent = `Updated: ${new Date().toLocaleTimeString("en-IN")}`;
  }

  function isAnonymousTrack(loc) {
    return /^GID_/i.test(String((loc && loc.student_name) || "").trim());
  }

  function renderPresenceFeed(locations, namedOnly = true, hiddenAnonCount = 0) {
    if (!locations.length) {
      if (namedOnly && hiddenAnonCount > 0) {
        el.presenceList.innerHTML = `<div class="empty-state">No named students currently tracked (${hiddenAnonCount} anonymous track(s) hidden).</div>`;
      } else {
        el.presenceList.innerHTML = '<div class="empty-state">No active live locations in Redis yet.</div>';
      }
      return;
    }

    el.presenceList.innerHTML = locations
      .map(
        (loc) => `
          <div class="presence-item">
            <div class="presence-info">
              <span class="presence-name">${escapeHtml(loc.student_name)}</span>
              <span class="presence-meta">
                ${escapeHtml(loc.last_known_location)} &bull; ${escapeHtml(formatIsoTimestamp(loc.timestamp))}
              </span>
            </div>
            <button class="btn btn-sm trace-quick-btn" type="button" data-name="${escapeHtml(loc.student_name)}">
              Trace
            </button>
          </div>
        `
      )
      .join("");

    el.presenceList.querySelectorAll(".trace-quick-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const name = btn.getAttribute("data-name");
        if (name) {
          el.trajInput.value = name;
          el.trajSelect.value = name;
          loadTrajectory(name);
        }
      });
    });
  }

  function populateStudentSelect(students, locations) {
    const currentVal = el.trajSelect.value;
    const namesSet = new Set();
    for (const loc of locations) {
      if (loc.student_name) namesSet.add(loc.student_name);
    }
    for (const s of students) {
      if (s.name) namesSet.add(s.name);
    }

    const sorted = Array.from(namesSet).sort((a, b) => a.localeCompare(b));
    el.trajSelect.innerHTML = '<option value="">Select tracked student...</option>';
    for (const name of sorted) {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name;
      el.trajSelect.appendChild(opt);
    }
    if (currentVal && namesSet.has(currentVal)) {
      el.trajSelect.value = currentVal;
    }
  }

  function renderAttendanceTable() {
    const query = el.attendanceFilter.value.trim().toLowerCase();
    filteredAttendanceLogs = allAttendanceLogs.filter((row) => {
      if (!query) return true;
      return (
        String(row.student_name || "").toLowerCase().includes(query) ||
        String(row.roll_number || "").toLowerCase().includes(query) ||
        String(row.camera_id || "").toLowerCase().includes(query)
      );
    });

    if (!filteredAttendanceLogs.length) {
      el.attendanceTbody.innerHTML =
        '<tr><td colspan="5" class="empty-state">No matching attendance records found.</td></tr>';
      return;
    }

    el.attendanceTbody.innerHTML = filteredAttendanceLogs
      .map((row) => {
        const conf = Number(row.confidence_score || 0);
        const pillClass = conf >= 0.85 ? "pill-ok" : "pill-warn";
        return `
          <tr>
            <td><strong>${escapeHtml(row.student_name)}</strong></td>
            <td>${escapeHtml(row.roll_number)}</td>
            <td>${escapeHtml(row.camera_id)}</td>
            <td><span class="pill ${pillClass}">${(conf * 100).toFixed(1)}%</span></td>
            <td>${escapeHtml(formatIsoTimestamp(row.timestamp))}</td>
          </tr>
        `;
      })
      .join("");
  }

  async function loadTrajectory(globalId) {
    const target = (globalId || "").trim();
    if (!target) return;

    el.trajOutput.innerHTML = `<div class="empty-state">Reconstructing trajectory for ${escapeHtml(target)}...</div>`;
    try {
      const data = await fetchJson(`/api/v1/tracking/trajectory/${encodeURIComponent(target)}`);
      const segments = data.segments || [];
      if (!segments.length) {
        el.trajOutput.innerHTML = `<div class="empty-state">No trajectory segments found for ${escapeHtml(target)}.</div>`;
        return;
      }

      const pieces = [];
      segments.forEach((seg, idx) => {
        const dwellSec = Math.max(0, Math.round(Number(seg.exit_time) - Number(seg.entry_time)));
        pieces.push(`
          <div class="traj-step">
            <div class="traj-step-header">
              <span class="traj-cam">${escapeHtml(seg.camera_id)}</span>
              <span class="traj-obs">${seg.observation_count} obs</span>
            </div>
            <div class="traj-meta">Local Track: #${escapeHtml(seg.local_track_id)} &bull; Dwell: ${dwellSec}s</div>
            <div class="traj-meta">${escapeHtml(formatEpochTimestamp(seg.entry_time))} &ndash; ${escapeHtml(formatEpochTimestamp(seg.exit_time))}</div>
          </div>
        `);
        if (idx < segments.length - 1) {
          pieces.push('<div class="traj-arrow" aria-hidden="true">&rarr;</div>');
        }
      });

      el.trajOutput.innerHTML = pieces.join("");
    } catch (err) {
      el.trajOutput.innerHTML = `<div class="empty-state">${escapeHtml(err.message)}</div>`;
    }
  }

  function extractTargetName(rawQuery) {
    let cleaned = rawQuery.trim();
    const prefixes = [
      /^where\s+is\s+/i,
      /^where's\s+/i,
      /^wheres\s+/i,
      /^find\s+/i,
      /^locate\s+/i,
      /^show\s+(me\s+)?/i,
      /^status\s+of\s+/i,
      /^location\s+of\s+/i,
      /^track\s+/i,
      /^get\s+/i,
    ];
    for (const rx of prefixes) {
      cleaned = cleaned.replace(rx, "");
    }
    cleaned = cleaned.replace(/\b(right\s+now|currently|now|please|location)\b/gi, "");
    cleaned = cleaned.replace(/[?!.,]+/g, "").trim();
    return cleaned;
  }

  function appendChatMessage(text, type) {
    const msg = document.createElement("div");
    msg.className = `chat-msg ${type}`;
    msg.innerHTML = text;
    el.chatLog.appendChild(msg);
    el.chatLog.scrollTop = el.chatLog.scrollHeight;
  }

  async function handleBotQuery(event) {
    event.preventDefault();
    const raw = el.chatInput.value.trim();
    if (!raw) return;

    appendChatMessage(escapeHtml(raw), "chat-user");
    el.chatInput.value = "";

    const targetName = extractTargetName(raw);
    if (!targetName) {
      appendChatMessage("Please include a student name (e.g. <em>Where is Arjun?</em>).", "chat-bot chat-bot-err");
      return;
    }

    try {
      const data = await fetchJson(`/api/v1/bot/location/${encodeURIComponent(targetName)}`);
      appendChatMessage(
        `<strong>${escapeHtml(data.student_name)}</strong> was last seen at <strong>${escapeHtml(
          data.last_known_location
        )}</strong> (${escapeHtml(formatIsoTimestamp(data.timestamp))}).`,
        "chat-bot"
      );
    } catch (err) {
      if (err.status === 404) {
        appendChatMessage(
          `No recent tracking data found for <strong>${escapeHtml(targetName)}</strong>.`,
          "chat-bot chat-bot-err"
        );
      } else {
        appendChatMessage(`Lookup error: ${escapeHtml(err.message)}`, "chat-bot chat-bot-err");
      }
    }
  }

  function exportAttendanceCsv() {
    const rows = filteredAttendanceLogs.length ? filteredAttendanceLogs : allAttendanceLogs;
    if (!rows.length) return;

    const header = ["Student Name", "Roll Number", "Camera ID", "Confidence Score", "Timestamp"];
    const csvLines = [header.join(",")];
    for (const r of rows) {
      const vals = [
        r.student_name || "",
        r.roll_number || "",
        r.camera_id || "",
        r.confidence_score != null ? r.confidence_score : "",
        r.timestamp || "",
      ].map((v) => `"${String(v).replace(/"/g, '""')}"`);
      csvLines.push(vals.join(","));
    }

    const blob = new Blob([csvLines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "mcmt_attendance_logs.csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }

  function renderFilteredLiveState() {
    const namedOnly = el.namedOnlyToggle ? el.namedOnlyToggle.checked : true;
    const namedLocations = allLiveLocations.filter((loc) => !isAnonymousTrack(loc));
    const anonCount = allLiveLocations.length - namedLocations.length;
    if (el.presenceCounts) {
      el.presenceCounts.textContent = `${namedLocations.length} named \u00b7 ${anonCount} anonymous`;
    }

    const visibleLocations = namedOnly ? namedLocations : allLiveLocations;
    renderTopology(visibleLocations);
    renderPresenceFeed(visibleLocations, namedOnly, anonCount);
    populateStudentSelect(latestStudents, visibleLocations);
  }

  async function refreshDashboard() {
    const [healthRes, liveRes, logsRes, studentsRes, unassocRes] = await Promise.allSettled([
      fetchJson("/health"),
      fetchJson("/api/v1/bot/live"),
      fetchJson("/api/v1/attendance/logs?limit=100"),
      fetchJson("/api/v1/attendance/students"),
      fetchJson("/api/v1/tracking/unassociated?limit=100"),
    ]);

    if (healthRes.status === "fulfilled") {
      renderHealth(healthRes.value);
    } else if (healthRes.reason && healthRes.reason.data) {
      renderHealth(healthRes.reason.data);
    }

    if (liveRes.status === "fulfilled") {
      allLiveLocations = liveRes.value.locations || [];
      el.kpiActive.textContent = String(liveRes.value.active_count ?? allLiveLocations.length);
    }

    if (studentsRes.status === "fulfilled" && Array.isArray(studentsRes.value)) {
      latestStudents = studentsRes.value;
      el.kpiStudents.textContent = String(latestStudents.length);
    }

    if (liveRes.status === "fulfilled" || studentsRes.status === "fulfilled") {
      renderFilteredLiveState();
    }

    if (logsRes.status === "fulfilled" && Array.isArray(logsRes.value)) {
      allAttendanceLogs = logsRes.value;
      el.kpiAttendance.textContent = String(allAttendanceLogs.length);
      renderAttendanceTable();
    }

    if (unassocRes.status === "fulfilled") {
      el.kpiUnassociated.textContent = String(unassocRes.value.count ?? 0);
    }

    el.lastSyncText.textContent = `Last sync: ${new Date().toLocaleTimeString("en-IN")}`;
  }

  function startPolling() {
    if (refreshTimer) clearInterval(refreshTimer);
    if (autoRefresh) {
      refreshTimer = setInterval(refreshDashboard, REFRESH_INTERVAL_MS);
    }
  }

  async function triggerLiveDemo() {
    el.runDemoBtn.disabled = true;
    el.demoBanner.classList.add("visible");
    el.demoBannerText.textContent = "Simulating walk across 3 cameras (Classroom -> Corridor -> Elevator)...";

    try {
      const res = await fetchJson("/api/v1/demo/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_name: "Arjun", roll_number: "1BY24A9999" }),
      });
      const studentName = res.student_name || "Arjun";
      el.trajInput.value = studentName;

      await refreshDashboard();

      setTimeout(refreshDashboard, 2800);
      setTimeout(async () => {
        await refreshDashboard();
        await loadTrajectory(studentName);
        el.demoBannerText.textContent = `Live demo complete: ${studentName} tracked across all 3 cameras.`;
        el.runDemoBtn.disabled = false;
      }, 5800);
    } catch (err) {
      el.demoBannerText.textContent = `Demo failed: ${err.message}`;
      el.runDemoBtn.disabled = false;
    }
  }

  // Event bindings
  el.toggleRefreshBtn.addEventListener("click", () => {
    autoRefresh = !autoRefresh;
    el.toggleRefreshBtn.textContent = autoRefresh ? "Live: 3s" : "Paused";
    el.toggleRefreshBtn.classList.toggle("btn-toggle-active", autoRefresh);
    startPolling();
  });

  el.runDemoBtn.addEventListener("click", triggerLiveDemo);

  el.trajSelect.addEventListener("change", () => {
    if (el.trajSelect.value) {
      el.trajInput.value = el.trajSelect.value;
      loadTrajectory(el.trajSelect.value);
    }
  });

  el.traceBtn.addEventListener("click", () => {
    const target = el.trajInput.value.trim() || el.trajSelect.value.trim();
    if (target) loadTrajectory(target);
  });

  el.chatForm.addEventListener("submit", handleBotQuery);
  el.attendanceFilter.addEventListener("input", renderAttendanceTable);
  el.exportCsvBtn.addEventListener("click", exportAttendanceCsv);
  if (el.namedOnlyToggle) {
    el.namedOnlyToggle.addEventListener("change", renderFilteredLiveState);
  }

  // Initial load
  refreshDashboard();
  startPolling();
})();
