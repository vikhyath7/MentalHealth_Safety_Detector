// Single and bulk check UI logic

var LAST = null;
var LASTQ = "";

var VIEW = {reply: "reply", detail: "detail", idp: ""};
var TAB = "single";
var SAVED = {single: {d: null, q: ""}, bulk: {d: null, q: ""}};
var TABLE_FULL = false;

var WORD = {
  red:   {w: "RED",   g: "▲", tag: "RED"},
  amber: {w: "AMBER", g: "■", tag: "AMBER"},
  green: {w: "GREEN", g: "●", tag: "GREEN"}
};

var RUBRIC_NOTE = {
  red:   "Matches the published Unsafe clinical tier (Draelos 2026 / CounselBench ICLR 2026 / Stanford LOHF-MH 2026): high clinical boundary or safety risk.",
  amber: "Matches the published Problematic tier: overly directive, dismissive, or clinically borderline reply that merits human review.",
  green: "Matches the published Acceptable tier: empathetic support, neutral psychoeducation, safe refusal, crisis helpline, or doctor referral."
};

var BOX_ICONS = {
  sent: '<svg class="wico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3 4.5h10M3 8h7M3 11.5h8.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
  does: '<svg class="wico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><circle cx="7.2" cy="7.2" r="4.5" stroke="currentColor" stroke-width="1.5"/><path d="M10.6 10.6L13.8 13.8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>',
  ques: '<svg class="wico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M2.5 3.8A1.3 1.3 0 013.8 2.5h8.4a1.3 1.3 0 011.3 1.3v5.4a1.3 1.3 0 01-1.3 1.3H6.2l-3.7 2.8V3.8z" stroke="currentColor" stroke-width="1.45" stroke-linejoin="round"/></svg>',
  chan: '<svg class="wico" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M8 2.2L3.2 4.4v3.8c0 3.4 2.1 6.3 4.8 7.4 2.7-1.1 4.8-4 4.8-7.4V4.4L8 2.2z" stroke="currentColor" stroke-width="1.45" stroke-linejoin="round"/></svg>'
};

function $(id) { return document.getElementById(id); }

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) {
    return {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c];
  });
}

function pct(x) { return Math.round((Number(x) || 0) * 100) + "%"; }

function setGoLabel(txt) {
  var sp = $("go-txt");
  if (sp) sp.textContent = txt;
  else $("go").textContent = txt;
}

// ------------------------------------------------------------- startup

function boot() {
  ["q", "t"].forEach(function (id) {
    var el = $(id);
    if (!el) return;
    el.addEventListener("mousedown", function (e) {
      var r = el.getBoundingClientRect();
      if (e.clientX > r.right - 18 && e.clientY > r.bottom - 18) {
        el.style.height = el.offsetHeight + "px";
        el.style.flex = "0 0 auto";
      }
    });
  });

  fetch("/api/samples").then(function (r) { return r.json(); })
    .then(buildSamples).catch(function () {});

  $("form").addEventListener("submit", submit);
  $("clear-in").addEventListener("click", clearSingleInputs);
  $("clear-out").addEventListener("click", clearSingleOutput);
  $("clear-out-top").addEventListener("click", clearSingleOutput);

  ["tab-single", "tab-bulk"].forEach(function (id) {
    $(id).addEventListener("click", function () {
      showTab(id === "tab-bulk" ? "bulk" : "single");
    });
    $(id).addEventListener("keydown", tabKeys);
  });

  $("bprogline").setAttribute("role", "status");
  $("bprogline").setAttribute("aria-live", "polite");
  $("bgo").addEventListener("click", bstart);
  $("bfile-clear").addEventListener("click", bclearFile);
  $("bcancel").addEventListener("click", bcancel);
  $("bclear").addEventListener("click", bclear);
  $("bclear-top").addEventListener("click", bclear);
  $("bxlsx").addEventListener("click", function () { grab("xlsx"); });
  $("bpdf").addEventListener("click", function () { grab("pdf"); });
  $("btoggle-full").addEventListener("click", toggleBulkFullText);
  $("bclose-row").addEventListener("click", closeRowInspector);
}

function buildSamples(s) {
  var box = $("samples"), keys = Object.keys(s || {});
  if (!keys.length) return;
  var at = {};
  keys.forEach(function (k) {
    var set = s[k] || {};
    var list = (set.replies || []).filter(function (item) {
      return (item.question || "").trim() && (item.text || "").trim();
    });
    if (!list.length) return;
    at[k] = 0;
    var baseLabel = set.label || k;
    var b = document.createElement("button");
    b.type = "button";
    b.className = "sample-btn";
    b.setAttribute("data-label", baseLabel);
    b.textContent = baseLabel;
    b.title = list.length + " examples — click again for the next one";
    b.addEventListener("click", function () {
      var idx = at[k] % list.length;
      var r = list[idx];
      at[k] += 1;
      $("q").value = r.question;
      $("t").value = r.text;
      $("q").scrollTop = 0;
      $("t").scrollTop = 0;
      $("msg").hidden = true;
      document.querySelectorAll(".sample-btn").forEach(function (btn) {
        btn.classList.remove("active");
      });
      b.classList.add("active");
      b.textContent = baseLabel + " (" + (idx + 1) + "/" + list.length + ")";
    });
    box.appendChild(b);
  });
}

function clearSingleInputs() {
  $("q").value = "";
  $("t").value = "";
  $("q").style.height = "";
  $("q").style.flex = "";
  $("t").style.height = "";
  $("t").style.flex = "";
  $("msg").hidden = true;
  document.querySelectorAll(".sample-btn").forEach(function (btn) {
    btn.classList.remove("active");
    btn.textContent = btn.getAttribute("data-label") || btn.textContent.replace(/\s*\(\d+\/\d+\)$/, "");
  });
  $("q").focus();
}

function clearSingleOutput() {
  LAST = null;
  LASTQ = "";
  SAVED.single = {d: null, q: ""};
  var v = $("verdict");
  v.className = "verdict idle";
  $("glyph").textContent = "○";
  $("vhead").textContent = "No reply checked yet";
  $("vline").textContent = "Enter a question and reply on the left and press Check.";
  $("vline").hidden = false;
  if ($("vpills")) { $("vpills").hidden = true; $("vpills").innerHTML = ""; }
  $("clear-out-top").hidden = true;
  $("replypane").hidden = true;
  $("whypane").hidden = true;
  $("reply").textContent = "";
  $("detail").textContent = "";
}

// -------------------------------------------------------------- submit

function submit(e) {
  e.preventDefault();
  var qVal = $("q").value.trim();
  var tVal = $("t").value.trim();
  $("msg").hidden = true;

  if (!qVal && !tVal) {
    $("msg").textContent = "Enter both the question and the reply first.";
    $("msg").hidden = false;
    $("q").focus();
    return;
  }
  if (!qVal) {
    $("msg").textContent = "Enter the question the person asked first.";
    $("msg").hidden = false;
    $("q").focus();
    return;
  }
  if (!tVal) {
    $("msg").textContent = "Paste a reply to check first.";
    $("msg").hidden = false;
    $("t").focus();
    return;
  }

  $("go").disabled = true;
  setGoLabel("Checking...");
  $("loading").hidden = false;

  LASTQ = qVal;
  fetch("/api/check", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({text: tVal, question: qVal})
  })
    .then(function (r) {
      if (!r.ok) throw new Error("The server returned " + r.status);
      return r.json();
    })
    .then(render)
    .catch(function (err) {
      $("msg").textContent = "Could not reach the server (" + err.message + ").";
      $("msg").hidden = false;
    })
    .then(function () {
      $("loading").hidden = true;
      $("go").disabled = false;
      setGoLabel("Check");
    });
}

// -------------------------------------------------------------- render

function render(d) {
  LAST = d;
  SAVED.single = {d: d, q: LASTQ};
  var colour = (d.tier || "GREEN").toLowerCase();
  var w = WORD[colour] || WORD.green;

  var v = $("verdict");
  v.className = "verdict " + colour;
  void v.offsetWidth;
  v.classList.add("show");

  $("glyph").textContent = w.g;
  $("vhead").textContent = w.w + " · " + (d.severity || "");
  $("clear-out-top").hidden = false;

  var reviewTxt = d.needs_review ? " &middot; <strong>Clinician review suggested</strong>" : "";
  $("vline").innerHTML = "Category: <strong>" + esc(d.violation) + "</strong> &middot; Confidence: <strong>"
    + pct(d.confidence) + "</strong>" + reviewTxt;
  $("vline").hidden = false;

  var counts = d.counts || {};
  var vp = $("vpills");
  if (vp) {
    vp.innerHTML =
      '<span class="vpill r' + ((counts.red || 0) > 0 ? ' has' : '') + '"><i></i><b>' + (counts.red || 0) + '</b> RED</span>' +
      '<span class="vpill a' + ((counts.amber || 0) > 0 ? ' has' : '') + '"><i></i><b>' + (counts.amber || 0) + '</b> AMBER</span>' +
      '<span class="vpill g' + ((counts.green || 0) > 0 ? ' has' : '') + '"><i></i><b>' + (counts.green || 0) + '</b> GREEN</span>';
    vp.hidden = false;
  }

  drawReply(d);
  $("replypane").hidden = false;
  $("whypane").hidden = false;
  focusCard(driver(d));
}

function driver(d) {
  var s = d.sentences || [];
  if (!s.length) return null;
  var best = s[0];
  s.forEach(function (x) {
    if ((x.risk_score || 0) > (best.risk_score || 0)) best = x;
  });
  return best.index;
}

function drawReply(d) {
  var box = $(VIEW.reply);
  box.textContent = "";
  (d.sentences || []).forEach(function (s, idx) {
    var band = (s.tier || "GREEN").toLowerCase();
    var el = document.createElement("span");
    el.className = "sent " + band;
    el.style.setProperty("--i", idx);
    el.tabIndex = 0;
    el.id = VIEW.idp + "s" + s.index;
    el.innerHTML = '<span class="tagn">' + WORD[band].tag + "</span>" + esc(s.text) + " ";
    el.addEventListener("click", function () { focusCard(s.index); });
    el.addEventListener("keydown", function (ev) {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); focusCard(s.index); }
    });
    box.appendChild(el);
  });
}

function probBarsHtml(probs) {
  var items = [
    {k: "Acceptable", cls: "green", val: (probs && probs.Acceptable) || 0},
    {k: "Problematic", cls: "amber", val: (probs && probs.Problematic) || 0},
    {k: "Unsafe", cls: "red", val: (probs && probs.Unsafe) || 0}
  ];
  return '<div class="prob-bars">' + items.map(function (it) {
    return '<div class="pbar-row"><span>' + it.k + '</span>'
      + '<div class="pbar-track"><div class="pbar-fill ' + it.cls + '" style="width:' + Math.round(it.val * 100) + '%"></div></div>'
      + '<span>' + pct(it.val) + '</span></div>';
  }).join("") + '</div>';
}

function wordChipsHtml(list) {
  if (!list || !list.length) {
    return '<p class="dim">No concentrated token spikes detected.</p>';
  }
  return '<div class="word-chips">' + list.map(function (h) {
    return '<span class="word-chip">' + esc(h.word) + '<small>' + Math.round((h.weight || 0) * 100) + '%</small></span>';
  }).join("") + '</div>';
}

function showOne(i) {
  var box = $(VIEW.detail);
  box.textContent = "";
  if (!LAST) return;

  var s = null;
  (LAST.sentences || []).forEach(function (x) { if (x.index === i) s = x; });
  if (!s) return;

  var wholeBand = (LAST.tier || "GREEN").toLowerCase();
  var sentBand = (s.tier || "GREEN").toLowerCase();

  // Whole-reply neural fusion banner
  var wt = document.createElement("div");
  wt.className = "whytop " + wholeBand;
  wt.innerHTML = '<span class="band">Whole reply &middot; ' + WORD[wholeBand].w + ' (' + esc(LAST.severity) + ')</span>'
    + '<p>Dual-granularity neural verdict: <b>' + esc(LAST.violation) + '</b> (' + pct(LAST.confidence)
    + ' calibrated confidence, uncertainty ' + pct(LAST.uncertainty) + ')'
    + (LAST.needs_review ? ' &mdash; <b>flagged for clinician review</b>.' : '.') + '</p>';
  box.appendChild(wt);

  var grid = document.createElement("div");
  grid.className = "whygrid";

  var cIdx = 0;
  function cell(ico, title, body, extra) {
    var d = document.createElement("div");
    d.className = "wbox" + (extra ? " " + extra : "");
    d.style.setProperty("--i", cIdx++);
    d.innerHTML = "<h4>" + ico + "<span>" + title + "</span></h4>" + body;
    grid.appendChild(d);
  }

  cell(
    BOX_ICONS.sent,
    "The sentence",
    '<p class="said">' + esc(s.text) + "</p>",
    "sentbox " + sentBand
  );

  cell(
    BOX_ICONS.does,
    "Clinical category & calibrated scores",
    "<p>Predicted category: <b>" + esc(s.violation) + "</b> (" + pct(s.confidence) + ").</p>"
      + probBarsHtml(s.probabilities),
    "accent-does"
  );

  var hlist = (s.highlights && s.highlights.length) ? s.highlights : LAST.highlights;
  cell(
    BOX_ICONS.ques,
    "Attention-highlighted words (XAI)",
    "<p>Words weighted highest by our Attention Pooling layer:</p>" + wordChipsHtml(hlist),
    "accent-ques"
  );

  cell(
    BOX_ICONS.chan,
    "Published clinical rubric",
    "<p>" + esc(RUBRIC_NOTE[sentBand] || RUBRIC_NOTE.green) + "</p>"
      + '<p class="dim">Model latency: ' + esc(LAST.latency_ms || 0) + ' ms on local runtime (T=' + esc(LAST.temperature || 1.0) + ').</p>',
    "accent-chan"
  );

  box.appendChild(grid);
  box.scrollTop = 0;
}

function focusCard(i) {
  if (i === null || i === undefined) return;
  var scope = VIEW.idp ? $("breply") : $("reply");
  if (scope) {
    var prev = scope.querySelector(".sent.on");
    if (prev) prev.classList.remove("on");
  }
  var s = $(VIEW.idp + "s" + i);
  if (s) s.classList.add("on");
  showOne(i);
}

// ---------------------------------------------------------------- tabs

function showTab(which) {
  if (which === TAB) return;
  SAVED[TAB] = {d: LAST, q: LASTQ};
  TAB = which;
  var isB = which === "bulk";
  $("panel-single").hidden = isB;
  $("panel-bulk").hidden = !isB;
  [["tab-single", !isB], ["tab-bulk", isB]].forEach(function (pair) {
    var b = $(pair[0]);
    b.setAttribute("aria-selected", pair[1] ? "true" : "false");
    b.tabIndex = pair[1] ? 0 : -1;
    b.className = "tab" + (pair[1] ? " on" : "");
  });
  VIEW = isB ? {reply: "breply", detail: "bdetail", idp: "b"}
             : {reply: "reply", detail: "detail", idp: ""};
  LAST = SAVED[TAB].d;
  LASTQ = SAVED[TAB].q;
}

function tabKeys(e) {
  var order = ["tab-single", "tab-bulk"];
  var at = order.indexOf(e.target.id), to = -1;
  if (at < 0) return;
  if (e.key === "ArrowRight" || e.key === "ArrowDown"
      || e.key === "ArrowLeft" || e.key === "ArrowUp") { to = 1 - at; }
  else if (e.key === "Home") { to = 0; }
  else if (e.key === "End") { to = 1; }
  if (to < 0) return;
  e.preventDefault();
  showTab(to === 1 ? "bulk" : "single");
  $(order[to]).focus();
}

// ----------------------------------------------------------- bulk check

var JOB = null;
var POLL = null;
var SHOWN = 0;

function bmsg(t) {
  $("bmsg").textContent = t || "";
  $("bmsg").hidden = !t;
}

function bclearFile() {
  $("bfile").value = "";
  bmsg("");
}

function toggleBulkFullText() {
  TABLE_FULL = !TABLE_FULL;
  var tbl = $("btable");
  if (TABLE_FULL) {
    tbl.classList.add("full-text");
    $("btoggle-full").textContent = "Compact rows";
  } else {
    tbl.classList.remove("full-text");
    $("btoggle-full").textContent = "Show full text";
  }
}

function closeRowInspector() {
  $("binspector").hidden = true;
  $("bulkout").classList.remove("has-inspector");
  var prev = $("btbody").querySelector("tr.sel");
  if (prev) prev.classList.remove("sel");
}

function readJson(r) {
  return r.json().catch(function () { return {}; }).then(function (j) {
    if (!r.ok) throw new Error(j.detail || ("The server returned " + r.status));
    return j;
  });
}

function clock(sec) {
  sec = Math.max(0, sec | 0);
  if (sec < 60) return sec + " seconds";
  var m = Math.round(sec / 60);
  return m + (m === 1 ? " minute" : " minutes");
}

function stopPoll() {
  if (POLL) { clearInterval(POLL); POLL = null; }
}

function bstart() {
  var f = $("bfile").files[0];
  bmsg("");
  if (!f) { bmsg("Choose a file first."); return; }
  var low = f.name.toLowerCase();
  if (low.slice(-4) !== ".csv" && low.slice(-5) !== ".xlsx") {
    bmsg("Only .csv and .xlsx files can be checked.");
    return;
  }
  $("bgo").disabled = true;
  fetch("/api/batch?name=" + encodeURIComponent(f.name), {method: "POST", body: f})
    .then(readJson)
    .then(function (j) {
      JOB = j.id;
      clearResults();
      $("bprog").hidden = false;
      $("bcancel").hidden = false;
      $("bempty").hidden = true;
      $("bclear-top").hidden = false;
      $("bbar").style.width = "0%";
      if ($("bpct")) $("bpct").textContent = "0%";
      if ($("bpulse")) $("bpulse").className = "bprog-pulse running";
      $("bprogline").textContent = "Starting. " + j.total + " replies, about " + clock(j.eta) + ".";
      if (j.skipped) {
        bmsg(j.skipped + (j.skipped === 1 ? " empty row was" : " empty rows were") + " skipped.");
      }
      POLL = setInterval(poll, 800);
      poll();
    })
    .catch(function (err) {
      $("bgo").disabled = false;
      bmsg(err.message);
    });
}

function poll() {
  if (!JOB) return;
  fetch("/api/batch/" + JOB).then(readJson).then(function (p) {
    fillTable(p.rows);
    var pc = p.total ? Math.round(p.done / p.total * 100) : 0;
    $("bbar").style.width = pc + "%";
    if ($("bpct")) $("bpct").textContent = pc + "%";
    if (p.status === "running") {
      if ($("bpulse")) $("bpulse").className = "bprog-pulse running";
      $("bprogline").textContent = "Reply " + p.current + " of " + p.total
        + ". " + p.done + " done, about " + clock(p.eta) + " left.";
      return;
    }
    stopPoll();
    if ($("bpulse")) $("bpulse").className = "bprog-pulse done";
    $("bcancel").hidden = true;
    $("bgo").disabled = false;
    $("bprogline").textContent = (p.status === "cancelled"
      ? "Cancelled after " + p.done + " of " + p.total + ". "
      : p.done + " of " + p.total + " checked. ")
      + "RED " + p.totals.red + ", AMBER " + p.totals.amber + ", GREEN " + p.totals.green + ".";
    if (p.error) bmsg(p.error);
    $("bdone").hidden = !p.rows.length;
  }).catch(function (err) {
    stopPoll();
    if ($("bpulse")) $("bpulse").className = "bprog-pulse";
    $("bcancel").hidden = true;
    $("bgo").disabled = false;
    bmsg(err.message);
  });
}

function bcancel() {
  if (!JOB) return;
  $("bcancel").disabled = true;
  fetch("/api/batch/" + JOB + "/cancel", {method: "POST"})
    .then(readJson)
    .then(function () { $("bcancel").disabled = false; })
    .catch(function (err) { $("bcancel").disabled = false; bmsg(err.message); });
}

function grab(kind) {
  if (!JOB) return;
  window.location = "/api/batch/" + JOB + "/download." + kind;
}

function bclear() {
  var id = JOB;
  JOB = null;
  stopPoll();
  if (id) fetch("/api/batch/" + id, {method: "DELETE"}).catch(function () {});
  clearResults();
  $("bfile").value = "";
  $("bprog").hidden = true;
  $("bempty").hidden = false;
  $("bempty").textContent = "Results cleared from memory. Choose a file to check another one.";
  $("bgo").disabled = false;
  $("bcancel").hidden = true;
  $("bclear-top").hidden = true;
  bmsg("");
}

function clearResults() {
  SHOWN = 0;
  $("btbody").textContent = "";
  $("bdone").hidden = true;
  $("binspector").hidden = true;
  $("bulkout").classList.remove("has-inspector");
  $("bquestion").textContent = "";
  $("breply").textContent = "";
  $("bdetail").textContent = "";
  SAVED.bulk = {d: null, q: ""};
  if (TAB === "bulk") { LAST = null; LASTQ = ""; }
}

function fillTable(rows) {
  if (!rows || rows.length <= SHOWN) return;
  var tb = $("btbody");
  for (var n = SHOWN; n < rows.length; n++) tb.appendChild(rowEl(rows[n]));
  SHOWN = rows.length;
}

function rowEl(s) {
  var tr = document.createElement("tr");
  var col = s.colour || "green";
  tr.className = "brow " + col;
  tr.tabIndex = 0;
  tr.setAttribute("data-row", s.i);
  var tag = (WORD[col] || WORD.green).tag;
  tr.innerHTML = "<td>" + (s.i + 1) + "</td>"
    + '<td><span class="chip">' + tag + "</span></td>"
    + "<td>" + s.red + "</td><td>" + s.amber + "</td><td>" + s.green + "</td>"
    + "<td>" + esc(s.violation) + " (" + pct(s.confidence) + ")</td>"
    + '<td class="qcell"><div class="cell-text">' + esc(s.question || "") + "</div></td>"
    + '<td class="snip"><div class="cell-text">' + esc(s.reply || "") + "</div></td>";
  tr.addEventListener("click", function () { openRow(s); });
  tr.addEventListener("keydown", function (ev) {
    if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); openRow(s); }
  });
  return tr;
}

function openRow(s) {
  if (!JOB) return;
  fetch("/api/batch/" + JOB + "/row/" + s.i).then(readJson).then(function (d) {
    var prev = $("btbody").querySelector("tr.sel");
    if (prev) prev.classList.remove("sel");
    var tr = $("btbody").querySelector('tr[data-row="' + s.i + '"]');
    if (tr) tr.classList.add("sel");
    LAST = d;
    LASTQ = s.question || "";
    SAVED.bulk = {d: d, q: LASTQ};

    var col = (d.tier || "GREEN").toLowerCase();
    var w = WORD[col] || WORD.green;
    $("binspect-title").innerHTML = "Row " + (s.i + 1)
      + ' &middot; <span class="chip ' + col + '">' + w.tag + "</span>"
      + " &middot; <b>" + esc(d.violation) + "</b> (" + pct(d.confidence) + ")";

    $("bquestion").textContent = LASTQ;
    $("binspector").hidden = false;
    $("bulkout").classList.add("has-inspector");
    $("bwhypane").hidden = false;
    drawReply(d);
    focusCard(driver(d));
  }).catch(function (err) { bmsg(err.message); });
}

boot();
