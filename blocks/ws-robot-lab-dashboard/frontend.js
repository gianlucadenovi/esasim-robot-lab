// ── EsaSim block ──────────────────────────────────────────────────────
// Robot Lab · Dashboard (ws-robot-lab-dashboard) · version 30 · view, JavaScript: function render(ctx)
// A robot project in three tabs and a training dialog: the robot (profile, joints and motors, sensors wired to what the policy reads, 3D view of where they sit, JSON editor), the scenarios each on its o
// Workspace: Gianluca De Novi's workspace · Author: Gianluca De Novi
// Saved: 2026-12-01
//
// Inputs   ctx.input("id") gives { files, stream }; ctx.rows("id"), ctx.json("id"), ctx.text("id")
//   data        Stream                    Live · several · optional · The Setup block's live telemetry: training rows and captions
// Settings ctx.params.key
//   folder      text      Folder = "h1"
//   order       text      Order = ""
//   to          text      Block it drives = "setup"
//   backend     select    Train on = "NVIDIA" of NVIDIA | Auto | CPU
// EsaSim rewrites these lines from the block's definition each time it is saved: change the definition, not them.
// ── end of EsaSim block header ────────────────────────────────────────

/* Robot Lab · Dashboard: a robot project in tabs.

   Robot      the robot profile (robots/<robot>/<robot>.profile.json): what the robot is, its joints and motors, the sensors
              mounted on it and what each one feeds the policy; a JSON editor; a 3D view showing where each sensor sits
   Scenarios  the scenarios (tasks/*.task.json) in a stack; each opens on its own page: goal, commands, world, rewards,
              pushes and starts, training, JSON
   Settings   choices for the whole project
   Training   pick the scenarios to train, start, and watch the one that is learning: its robots in 3D, every number it
              sends as charts, warnings about bad trends, its settings, Stop; and the history of each trained scenario

   The buttons start runs of this flow with the Setup block's action (ctx.run); what the runs make is kept in the project
   folder named in Folder, which is where this view reads everything. Files changed from outside (by hand or by an agent)
   are read again after each run and marked. */
function render(ctx) {
  var P = ctx.params, THREE = ctx.THREE, saved = ctx.state || {};
  var folder = String(P.folder || 'h1').replace(/^\/+|\/+$/g, '');
  var node = String(P.to || 'setup');
  var esc = function (s) { return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };
  var KINDS = ['flat', 'rough', 'slope_up', 'slope_down', 'stairs_up', 'stairs_down', 'hurdles', 'boxes'];
  var KIND_LABEL = { flat: 'Flat', rough: 'Rough', slope_up: 'Slopes up', slope_down: 'Slopes down', stairs_up: 'Stairs up', stairs_down: 'Stairs down', hurdles: 'Hurdles', boxes: 'Blocks' };
  var AMOUNTS = [['slope', 'Steepest slope', 'rise/run'], ['stairs', 'Highest step', 'm'], ['hurdles', 'Highest hurdle', 'm'], ['boxes', 'Highest block', 'm'], ['rough', 'Roughest bumps', 'm']];
  var SENSOR_TYPES = {
    imu: { label: 'IMU', icon: '◎', color: 0x7b8cff }, joint_encoders: { label: 'Joint encoders', icon: '⟳', color: 0x34d399 },
    contact: { label: 'Contacts', icon: '▁', color: 0xfbbf24 }, state_estimator: { label: 'State estimator', icon: '∑', color: 0x60a5fa },
    depth_camera: { label: 'Depth camera', icon: '◫', color: 0xf472b6 }, lidar: { label: 'Lidar', icon: '✺', color: 0x2dd4bf },
    privileged: { label: 'Simulator truth', icon: String.fromCharCode(9733), color: 0xf87171 }, camera: { label: 'Camera', icon: '◫', color: 0xa78bfa }
  };
  var SOURCES_EXTRA = [{ id: 'command', name: 'Command', type: 'command', outputs: ['velocity_command'] }, { id: 'policy', name: 'Policy (its last action, its gait clock)', type: 'policy', outputs: ['last_action', 'gait_clock'] }];

  var S = {
    tab: saved.tab || 'robot', robotSub: saved.robotSub || 'overview', scenSub: saved.scenSub || 'goal', sel: saved.sel || null, sensor: saved.sensor || null,
    tasks: {}, orig: {}, order: [], status: null, cards: {}, imp: null, profile: null, profileOrig: null, profilePath: null, robotView: null,
    motors: {}, motorsOrig: {}, motorPath: {}, act: saved.act || null,
    test: saved.test || { mode: 'drive', speed: 0.8, difficulty: 'medium', push: 0.8 }, drv: { phase: saved.drvStart && Date.now() - saved.drvStart < 600000 ? 'starting' : 'idle', n: 0, live: null, summary: null, saved: [], note: '' }, drvStart: saved.drvStart || null, drives: [],
    outside: {}, dialog: false, trainView: saved.trainView || null, pick: saved.pick || null, queue: saved.queue || null, queueRun: saved.queueRun || null, startMode: saved.startMode || 'continue', msg: '', busy: false, settings: saved.settings || {}
  };

  // ── layout ──────────────────────────────────────────────────────────────────────────────────────────────────────
  ctx.el.innerHTML =
    '<style>' +
    '.rl{display:flex;flex-direction:column;height:100%;box-sizing:border-box;font-size:13px;color:var(--ink)}' +
    '.rl-head{display:flex;align-items:center;gap:10px;padding:8px 12px;border-bottom:1px solid var(--line);flex-wrap:wrap}' +
    '.rl-head b{font-size:15px}.rl-sp{flex:1}' +
    '.rl-tabs{display:flex;gap:2px;margin-left:14px}.rl-tabs button,.rl-sub button{background:none;border:0;border-bottom:2px solid transparent;padding:7px 11px;color:var(--ink-2);cursor:pointer;font:inherit}' +
    '.rl-tabs button.on,.rl-sub button.on{color:var(--accent);border-bottom-color:var(--accent);font-weight:600}' +
    '.rl-sub{display:flex;gap:2px;border-bottom:1px solid var(--line);padding:0 12px;flex-wrap:wrap}' +
    '.rl-body{flex:1;min-height:0;display:flex}' +
    '.rl-card{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:auto;min-height:0}' +
    '.rl-h{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink-3);margin:0;padding:10px 12px 4px;font-weight:600}' +
    '.rl-kv{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;padding:2px 12px 10px}.rl-kv>span:nth-child(odd){color:var(--ink-3)}' +
    '.rl-form{padding:8px 12px 12px;display:grid;grid-template-columns:170px 1fr;gap:8px 12px;align-items:center}' +
    '.rl-form>label{color:var(--ink-2)}.rl-form .full{grid-column:1/-1}' +
    '.rl-num{width:76px}.rl-pair{display:inline-flex;gap:6px;align-items:center}.rl-form>div{white-space:nowrap}' +
    '.rl-tbl{width:100%;border-collapse:collapse}.rl-tbl td,.rl-tbl th{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left;font-weight:normal}.rl-tbl th{color:var(--ink-3);font-size:11.5px}' +
    '.rl-b{display:inline-flex;align-items:center;font-size:11px;font-weight:600;padding:1px 7px;border-radius:99px;background:var(--panel-2);border:1px solid var(--line);color:var(--ink-3);white-space:nowrap}' +
    '.rl-b.good{color:var(--good);border-color:var(--good)}.rl-b.warn{color:var(--warn);border-color:var(--warn)}.rl-b.bad{color:var(--bad);border-color:var(--bad)}.rl-b.acc{color:var(--accent);border-color:var(--accent)}' +
    ':root{--run:#0e7490}:root.dark{--run:#22d3ee}.rl-b.run{background:var(--run);border-color:var(--run);color:var(--panel)}.rl-b.run .rl-spin{border-color:currentColor;border-right-color:transparent}' +
    '.rl-tbar{display:flex;align-items:center;gap:8px;padding:8px 12px;border-bottom:1px solid var(--line);flex-wrap:wrap}.rl-seg{display:flex;border:1px solid var(--line);border-radius:8px;overflow:hidden}.rl-seg button{background:none;border:0;padding:6px 12px;color:var(--ink-2);cursor:pointer;font:inherit}.rl-seg button.on{background:color-mix(in srgb,var(--accent) 16%,transparent);color:var(--accent);font-weight:600}' +
    '.rl-tgrid{flex:1;min-height:0;display:flex;padding:10px 12px}.rl-t3d{position:relative;flex:1;min-height:480px;border:1px solid var(--line);border-radius:10px;overflow:hidden;background:var(--panel-2)}' +
    '.rl-tside{position:absolute;top:10px;right:10px;width:250px;display:flex;flex-direction:column;gap:8px;z-index:3}.rl-tside .rl-trec{background:color-mix(in srgb,var(--panel) 88%,transparent);border-radius:8px;padding:4px 8px}.rl-tcard{background:color-mix(in srgb,var(--panel) 88%,transparent);backdrop-filter:blur(4px);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.rl-tbig{font-size:22px;font-weight:600;margin:2px 0}.rl-tbig.good{color:var(--good)}.rl-tbig.warn{color:var(--warn)}' +
    '.rl-hudcmd{margin-top:4px;padding-top:4px;border-top:1px solid var(--line)}.rl-hud{position:absolute;top:10px;left:10px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px;line-height:1.7;font-size:12px;z-index:2}.rl-hud kbd{display:inline-block;min-width:16px;text-align:center;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;margin-right:2px;font:11px/1.5 inherit;background:var(--panel-2)}' +
    '.rl-pad{position:absolute;bottom:12px;left:12px;display:grid;grid-template-columns:repeat(3,40px);gap:4px;z-index:2}.rl-pad .viz-btn{height:40px;padding:0;font-size:16px}.rl-pad .viz-btn.on{background:var(--accent);color:#fff;border-color:var(--accent)}' +
    '.rl-knobs{position:absolute;bottom:12px;right:10px;width:250px;box-sizing:border-box;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px 10px;z-index:2;font-size:12px}.rl-knobs input[type=range]{width:100%}' +
    '.rl-tstart{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:flex-end;padding-bottom:36px;box-sizing:border-box;gap:12px;z-index:2;pointer-events:none}.rl-tstart>*{pointer-events:auto}.rl-tstart>.rl-say{background:color-mix(in srgb,var(--panel) 92%,transparent);border:1px solid var(--line);border-radius:10px;padding:10px 14px;color:var(--ink);box-shadow:0 6px 24px rgba(0,0,0,.12)}' +
    '.rl-flash{position:absolute;top:12px;left:50%;transform:translateX(-50%);background:var(--panel);border:1px solid var(--line);border-radius:99px;padding:4px 12px;font-size:12px;opacity:0;transition:opacity .2s;z-index:3;pointer-events:none}.rl-flash.on{opacity:1}' +
    '.rl-trec{display:flex;align-items:center}.rl-recdot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#ef4444;margin-right:6px;animation:rlblink 1.2s infinite}@keyframes rlblink{50%{opacity:.25}}' +
    '.rl-verdict{width:min(520px,80%);margin:0;padding:12px 14px;box-sizing:border-box}' +
    '.rl-warn{color:var(--warn)}.rl-b.wait{border-style:dashed;color:var(--ink-2);background:transparent}.rl-sc.live .rl-bar i{background:var(--run)}' +
    '.rl-sc{border:1px solid var(--line);border-radius:10px;padding:8px 10px;background:var(--panel-2);cursor:pointer;position:relative}' +
    '.rl-sc.on,.rl-trh.on{outline:2px solid color-mix(in srgb,var(--accent) 60%,transparent);outline-offset:2px}' +
    // a scenario's state, the same colours everywhere: training now, trained, still to train
    '.rl-st-run{border:1px solid var(--run)!important;background:color-mix(in srgb,var(--run) 10%,var(--panel))!important;box-shadow:inset 4px 0 0 var(--run)}' +
    '.rl-st-done{border:1px solid color-mix(in srgb,var(--good) 45%,var(--line))!important;background:color-mix(in srgb,var(--good) 8%,var(--panel))!important;box-shadow:inset 4px 0 0 var(--good)}' +
    '.rl-st-todo{border:1px dashed color-mix(in srgb,var(--ink-3) 60%,transparent)!important;background:transparent!important;box-shadow:inset 4px 0 0 color-mix(in srgb,var(--ink-3) 35%,transparent)}' +
    '.rl-stleg{display:flex;gap:10px;flex-wrap:wrap;font-size:11.5px;color:var(--ink-3);padding:2px 2px 0}.rl-stleg i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px;vertical-align:-1px}' +
    '.rl-stleg .r{background:var(--run)}.rl-stleg .d{background:var(--good)}.rl-stleg .t{border:1px dashed var(--ink-3)}' +
    '.rl-sc .t{font-weight:600;margin:5px 0 2px}.rl-sc .m{font-size:11.5px;color:var(--ink-3);line-height:1.35}' +
    '.rl-bar{height:5px;border-radius:3px;background:var(--line);margin:6px 0 2px;overflow:hidden}.rl-bar i{display:block;height:100%;background:var(--accent);transition:width .6s}' +
    '.rl-row{display:flex;justify-content:space-between;align-items:center;gap:6px}.rl-st{display:flex;gap:10px;margin-top:5px;flex-wrap:wrap}.rl-st span{font-size:11.5px;color:var(--ink-3)}.rl-st b{color:var(--ink);font-weight:600}' +
    '.rl-spin{display:inline-block;width:9px;height:9px;border:2px solid currentColor;border-right-color:transparent;border-radius:50%;animation:rlspin .9s linear infinite;vertical-align:-1px;margin-right:5px;box-sizing:border-box}@keyframes rlspin{to{transform:rotate(360deg)}}' +
    '.rl-say{padding:0 12px 10px;font-size:12.5px;line-height:1.45;color:var(--ink-2)}' +
    '.rl-big{font-size:21px;font-weight:650}.rl-tiles{display:grid;grid-template-columns:1fr 1fr;gap:8px;padding:4px 12px 10px}' +
    '.rl-tile{border:1px solid var(--line);border-radius:8px;padding:6px 8px}.rl-tile .l{font-size:11px;color:var(--ink-3)}' +
    '.rl-note{margin:8px 12px;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:var(--panel-2);font-size:12.5px;line-height:1.45}' +
    '.rl-note.warn{border-color:var(--warn)}.rl-note.bad{border-color:var(--bad)}' +
    '.rl-stack{width:250px;flex:none;border-right:1px solid var(--line);overflow:auto;padding:10px;display:flex;flex-direction:column;gap:8px}' +
    '.rl-page{flex:1;min-width:0;display:flex;flex-direction:column}' +
    '.rl-pane{flex:1;min-height:0;overflow:auto}' +
    '.rl-split{display:grid;grid-template-columns:minmax(380px,1fr) minmax(360px,1fr);gap:10px;padding:10px;flex:1;min-height:0}' +
    '.rl-3d{position:relative;min-height:320px;border-radius:10px;overflow:hidden;background:var(--panel-2);border:1px solid var(--line)}' +
    '.rl-3d canvas{display:block;width:100%;height:100%;cursor:grab}.rl-3d .cap{position:absolute;left:10px;bottom:8px;font-size:11.5px;color:var(--ink-3);pointer-events:none}' +
    '.rl-diag{overflow:auto}.rl-diag svg{display:block}' +
    '.rl-diag .blk{cursor:pointer}.rl-diag .blk:hover rect.box{stroke:var(--accent)}' +
    '.rl-ed{display:flex;flex-direction:column;height:100%;min-height:0}.rl-ed .cm-editor{height:100%}.rl-ed-wrap{flex:1;min-height:0;border:1px solid var(--line);border-radius:8px;overflow:hidden;margin:10px 12px 0}' +
    '.rl-ed-msg{padding:6px 12px 10px;font-size:12px}' +
    '.rl-fallback{display:flex;height:100%;font-family:var(--mono,ui-monospace,monospace);font-size:12px;line-height:18px}.rl-fallback pre{margin:0;padding:8px 6px;text-align:right;color:var(--ink-3);background:var(--panel-2);user-select:none;overflow:hidden}' +
    '.rl-fallback textarea{flex:1;border:0;outline:0;resize:none;padding:8px;font:inherit;line-height:inherit;background:var(--panel);color:var(--ink);white-space:pre;tab-size:2}' +
    '.rl-dlg{position:absolute;inset:0;background:color-mix(in srgb,#000 45%,transparent);display:flex;align-items:center;justify-content:center;z-index:20}' +
    '.rl-dlg>div{width:min(1100px,96%);height:min(720px,94%);background:var(--panel);border:1px solid var(--line);border-radius:12px;display:flex;flex-direction:column;box-shadow:0 20px 60px rgba(0,0,0,.35)}' +
    '.rl-dlg .dh{display:flex;align-items:center;gap:10px;padding:10px 14px;border-bottom:1px solid var(--line)}.rl-dlg .db{flex:1;min-height:0;display:grid;grid-template-columns:360px 1fr}' +
    '.rl-dlg .dl{border-right:1px solid var(--line);overflow:auto;padding:10px;display:flex;flex-direction:column;gap:8px}.rl-dlg .dr{overflow:auto}' +
    '.rl-pick{display:flex;gap:8px;align-items:flex-start}.rl-pick input{margin-top:6px}.rl-pick .rl-sc{flex:1}' +
    '.rl-x{background:none;border:0;color:var(--ink-3);font-size:18px;cursor:pointer;padding:2px 6px}' +
    '.rl-train-btn{display:inline-flex;align-items:center;gap:6px}' +
    '.rl-msg{white-space:pre-wrap}.rl-dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--warn);margin-left:5px;vertical-align:1px}' +
    '.rl-tr{flex:1;min-height:0;display:flex}.rl-tr-side{width:270px;flex:none;border-right:1px solid var(--line);overflow:auto;padding-bottom:12px}.rl-tr-main{flex:1;min-width:0;overflow:auto;padding:10px 14px 16px}' +
    '.rl-trhead{display:flex;align-items:center;gap:10px;flex-wrap:wrap}.rl-trhead b{font-size:15px}.rl-trhead .viz-btn{margin-left:auto}' +
    '.rl-tr-grid{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(340px,1fr);gap:12px;margin-top:10px;align-items:start}.rl-tr-grid.no3d{grid-template-columns:1fr}.rl-tr-grid.no3d .rl-tr-right{display:grid;grid-template-columns:minmax(340px,1fr) minmax(0,1.4fr);gap:12px;align-items:start}.rl-tr-right{display:flex;flex-direction:column;gap:10px;min-width:0}.rl-tr-3d{min-height:240px;max-height:1400px;resize:vertical;overflow:hidden}.rl-sec2{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:4px 16px;margin-top:6px}.rl-sec2 .rl-chgrid{grid-template-columns:repeat(2,minmax(0,1fr))}.rl-terms{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:0 22px}.rl-terms h5{grid-column:1/-1;margin:10px 0 2px;font-size:11px;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--ink-3)}.rl-term{display:grid;grid-template-columns:minmax(0,1fr) 130px 70px;align-items:center;gap:10px;padding:5px 2px;border-bottom:1px solid var(--line)}.rl-term .v{text-align:right;font-variant-numeric:tabular-nums}.rl-term svg{display:block}.rl-tr3dnote{margin-left:auto}' +
    '.rl-trpick{display:flex;flex-direction:column;gap:4px;padding:0 12px}.rl-trpick .rl-pick{align-items:center}.rl-trpick .rl-pick input{margin:0}' +
    '.rl-trform{padding:8px 12px;grid-template-columns:1fr;gap:3px}.rl-trform>div{white-space:normal}.rl-trform select{width:100%}' +
    '.rl-trq{padding:6px 9px;border-radius:8px;margin-bottom:5px}.rl-trq.rl-st-todo{color:var(--ink-2)}.rl-trstop{display:flex;flex-direction:column;gap:6px;margin:10px 0 6px}' +
    '.rl-trhist{display:flex;flex-direction:column;gap:6px;padding:0 12px}.rl-trh{border:1px solid var(--line);border-radius:8px;padding:7px 9px;background:var(--panel-2)}.rl-trh.on{border-color:var(--accent);background:var(--panel)}.rl-trh.dim{opacity:.7;background:none}' +
    '.rl-trhb{display:flex;gap:6px;margin-top:6px}.rl-trhb .viz-btn{padding:3px 9px;font-size:12px}' +
    '.rl-chgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px}.rl-chgrid.small{grid-template-columns:repeat(auto-fill,minmax(190px,1fr))}' +
    '.rl-ch{border:1px solid var(--line);border-radius:8px;padding:6px 8px;background:var(--panel)}.rl-chh{display:flex;justify-content:space-between;gap:8px;font-size:12px;color:var(--ink-2);margin-bottom:3px}.rl-chh b{font-weight:600}' +
    '.rl-chbox{position:relative}.rl-chbox svg{display:block;width:100%}.rl-chax{position:absolute;top:0;bottom:0;left:2px;display:flex;flex-direction:column;justify-content:space-between;font-size:10px;color:var(--ink-3);pointer-events:none}' +
    '.rl-chtip{display:none;position:absolute;top:2px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:2px 6px;font-size:11px;white-space:nowrap;pointer-events:none;z-index:2}' +
    '.rl-chfoot{display:flex;justify-content:space-between;gap:8px;font-size:10.5px;color:var(--ink-3);margin-top:2px}.rl-chfoot i{display:inline-block;width:8px;height:3px;border-radius:2px;margin:0 3px 2px 6px;vertical-align:middle}' +
    '.rl-chempty{display:flex;align-items:center;justify-content:center;color:var(--ink-3);font-size:12px}' +
    '.rl-trset{grid-template-columns:150px 1fr;padding-left:0;max-width:980px}.rl-rw{display:inline-block;margin:0 4px 3px 0;padding:0 6px;border-radius:99px;background:var(--panel-2);border:1px solid var(--line);font-size:11.5px}.rl-rw.neg{color:var(--ink-3)}' +
    '.rl-big.good{color:var(--good)}.rl-big.warn{color:var(--warn)}' +
    '</style>' +
    '<div class="rl" style="position:relative">' +
    '<div class="rl-head"><b>Robot Lab</b><span class="viz-muted rl-folder"></span>' +
    '<div class="rl-tabs"><button data-tab="robot">Robot</button><button data-tab="scen">Scenarios</button><button data-tab="train">Training</button><button data-tab="test">Test</button><button data-tab="settings">Settings</button></div>' +
    '<span class="rl-sp"></span><span class="viz-small viz-muted rl-msg"></span>' +
    '<button class="viz-btn rl-check">Check</button><button class="viz-btn rl-save">Save</button>' +
    '<button class="viz-btn primary rl-train-btn rl-train">Training</button></div>' +
    '<div class="rl-body"></div><div class="rl-dlg-host"></div></div>';
  var $ = function (s) { return ctx.el.querySelector(s); };
  $('.rl-folder').textContent = '· ' + folder + '/';
  function remember() { ctx.saveState({ tab: S.tab, robotSub: S.robotSub, scenSub: S.scenSub, sel: S.sel, sensor: S.sensor, pick: S.pick, act: S.act, test: S.test, queue: S.queue, queueRun: S.queueRun, startMode: S.startMode, settings: S.settings, trainView: S.trainView, drvStart: S.drvStart || null }); }
  function spin() { return '<i class="rl-spin" style="animation-delay:-' + (Date.now() % 900) + 'ms"></i>'; }
  function get(o, path) { return path.split('.').reduce(function (x, k) { return x == null ? undefined : x[k]; }, o); }
  function set(o, path, v) {
    var ks = path.split('.'), x = o;
    for (var i = 0; i < ks.length - 1; i++) { var k = ks[i], nk = ks[i + 1]; if (x[k] == null) x[k] = /^\d+$/.test(nk) ? [] : {}; x = x[k]; }
    if (v === undefined) delete x[ks[ks.length - 1]]; else x[ks[ks.length - 1]] = v;
  }

  // ── reading the project ─────────────────────────────────────────────────────────────────────────────────────────
  function inFolder(a, sub) { return a.name.indexOf(folder + '/' + sub) === 0; }
  function load() {
    var list = ctx.assets.list(), jobs = [];
    list.filter(function (a) { return inFolder(a, 'tasks/') && /\.task\.json$/i.test(a.name); }).forEach(function (a) {
      var n = a.name.split('/').pop().replace(/\.task\.json$/i, '');
      jobs.push(ctx.assets.text(a).then(function (t) {
        var j = JSON.parse(t), was = S.orig[n];
        if (!ours && was !== undefined && was !== JSON.stringify(j) && !dirty(n)) S.outside[n] = true;
        S.orig[n] = JSON.stringify(j);
        if (!S.tasks[n] || !dirty(n)) S.tasks[n] = j;
      }, function () { }));
    });
    var st = list.filter(function (a) { return a.name === folder + '/status/setup.json'; })[0];
    if (st) jobs.push(ctx.assets.json(st).then(function (j) { S.status = j; }, function () { }));
    list.filter(function (a) { return inFolder(a, 'policies/') && /\/card\.json$/i.test(a.name); }).forEach(function (a) {
      var n = a.name.split('/').slice(-2)[0];
      jobs.push(ctx.assets.json(a).then(function (j) { S.cards[n] = j; }, function () { }));
    });
    var imp = list.filter(function (a) { return inFolder(a, 'robots/') && /\.import\.json$/i.test(a.name); })[0];
    if (imp) jobs.push(ctx.assets.json(imp).then(function (j) { S.imp = j; }, function () { }));
    // drives kept as tests: <folder>/tests/drives/<name>.drive.json
    S.drives = list.filter(function (a) { return inFolder(a, 'tests/drives/') && /\.drive\.json$/i.test(a.name) && !/\/last\.drive\.json$/i.test(a.name); }).map(function (a) { return a.name.split('/').pop().replace(/\.drive\.json$/i, ''); });
    // motor models: <folder>/actuators/<id>.actuator.json
    list.filter(function (a) { return inFolder(a, 'actuators/') && /\.actuator\.json$/i.test(a.name); }).forEach(function (a) {
      jobs.push(ctx.assets.text(a).then(function (t) {
        var j = JSON.parse(t), id = j.id || a.name.split('/').pop().replace(/\.actuator\.json$/i, '');
        if (!ours && S.motorsOrig[id] && S.motorsOrig[id] !== JSON.stringify(j) && !motorDirty(id)) S.outside.__profile = true;
        S.motorPath[id] = a.name; S.motorsOrig[id] = JSON.stringify(j);
        if (!S.motors[id] || !motorDirty(id)) S.motors[id] = j;
      }, function () { }));
    });
    var prof = list.filter(function (a) { return inFolder(a, 'robots/') && /\.profile\.json$/i.test(a.name); })[0];
    if (prof) jobs.push(ctx.assets.text(prof).then(function (t) {
      var j = JSON.parse(t);
      if (!ours && S.profileOrig && S.profileOrig !== JSON.stringify(j) && !profileDirty()) S.outside.__profile = true;
      S.profilePath = prof.name; S.profileOrig = JSON.stringify(j);
      if (!S.profile || !profileDirty()) S.profile = j;
    }, function () { }));
    return Promise.all(jobs).then(function () {
      var given = String(P.order || '').split(',').map(function (s) { return s.trim(); }).filter(Boolean);
      var names = Object.keys(S.tasks);
      S.order = given.filter(function (n) { return names.indexOf(n) >= 0; }).concat(names.filter(function (n) { return given.indexOf(n) < 0; }).sort());
      if (!S.sel || !S.tasks[S.sel]) S.sel = S.order[0] || null;
      if (!S.pick) S.pick = S.order.slice();
      if (!S.sensor && S.profile && S.profile.sensors && S.profile.sensors.length) S.sensor = S.profile.sensors[0].id;
      paintAll();
      loadRobotView();
    });
  }
  function dirty(n) { return S.tasks[n] && S.orig[n] !== undefined && JSON.stringify(S.tasks[n]) !== S.orig[n]; }
  function profileDirty() { return !!(S.profile && S.profileOrig && JSON.stringify(S.profile) !== S.profileOrig); }
  function motorDirty(id) { return !!(S.motors[id] && S.motorsOrig[id] && JSON.stringify(S.motors[id]) !== S.motorsOrig[id]); }
  function motorsDirty() { return Object.keys(S.motors).filter(motorDirty); }
  function changes() { return S.order.filter(dirty).length + (profileDirty() ? 1 : 0) + motorsDirty().length; }
  function robotViewName() { return (S.profile && S.profile.view) || (S.profile && S.profile.model ? S.profile.model.replace(/\.xml$/i, '.robot.json') : null); }
  function loadRobotView() {
    var nm = robotViewName();
    if (!nm || S.robotView) return;
    var a = ctx.assets.find([folder + '/view/' + nm, folder + '/robots/' + nm.replace(/\.robot\.json$/, '') + '/' + nm, nm]);
    if (!a) return;
    ctx.assets.json(a).then(function (j) { S.robotView = j; V.setRobot(j); if (TV) TV.setRobot(j); if (TRV) { TRV.setRobot(j); TRN.crowd = 0; } ingestTrain(); paintSensorsInView(); }, function () { });
  }

  // ── the 3D view: the robot in its default pose, and its sensors ─────────────────────────────────────────────────
  function makeViewer(live) {
    var box = document.createElement('div'); box.style.cssText = 'position:absolute;inset:0';
    var cap = document.createElement('div'); cap.className = 'cap';
    if (!THREE) { box.innerHTML = '<div class="viz-pad viz-muted">3D is not available here.</div>'; return { el: box, cap: cap, setRobot: function () { }, setSensors: function () { }, attach: function (p) { p.appendChild(box); }, play: function () { }, setGround: function () { }, setProps: function () { }, moveProps: function () { }, aim: function () { }, setTerrain: function () { }, follow: function () { }, crowd: function () { }, playMany: function () { }, clear: function () { } }; }
    var renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    // rendering: physically based, tone mapped, with soft shadows and a room's light to reflect (metal and paint read as such)
    if (THREE.SRGBColorSpace) renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.05;
    renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.VSMShadowMap;      // (soft shadows: the shadow map is blurred)
    box.appendChild(renderer.domElement); box.appendChild(cap);
    // the floor's reflection, as in the 3D scene view: half-size picture, blurred twice across and down
    var MR = { a: null, b: null, size: new THREE.Vector2(), U: { tMirror: { value: null }, uRes: { value: new THREE.Vector2(1, 1) }, uReflect: { value: 0 } } };
    var BLUR = new THREE.ShaderMaterial({ uniforms: { tDiffuse: { value: null }, uDir: { value: new THREE.Vector2() } }, depthTest: false, depthWrite: false,
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }',
      fragmentShader: 'uniform sampler2D tDiffuse; uniform vec2 uDir; varying vec2 vUv;\n'
        + 'void main(){ vec4 c = texture2D(tDiffuse, vUv) * 0.2270270270;\n'
        + ' c += (texture2D(tDiffuse, vUv + uDir * 1.3846153846) + texture2D(tDiffuse, vUv - uDir * 1.3846153846)) * 0.3162162162;\n'
        + ' c += (texture2D(tDiffuse, vUv + uDir * 3.2307692308) + texture2D(tDiffuse, vUv - uDir * 3.2307692308)) * 0.0702702703;\n'
        + ' gl_FragColor = c; }' });
    var BQ = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), BLUR), BCAM = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1); BQ.frustumCulled = false;
    var scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(35, 1, 0.01, 100);
    camera.up.set(0, 0, 1);
    try { var RE = THREE.addons && THREE.addons.RoomEnvironment; if (RE) { var pm = new THREE.PMREMGenerator(renderer); scene.environment = pm.fromScene(new RE(), 0.04).texture; pm.dispose(); } } catch (e) { }
    scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, scene.environment ? 0.55 : 1.6));
    var sun = new THREE.DirectionalLight(0xffffff, scene.environment ? 2.2 : 1.6); sun.position.set(2, -3, 4); scene.add(sun); scene.add(sun.target);
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.01; sun.shadow.radius = 5; sun.shadow.blurSamples = 10;
    (function (c) { c.left = -3.5; c.right = 3.5; c.top = 3.5; c.bottom = -3.5; c.near = 0.1; c.far = 30; })(sun.shadow.camera);
    // as the 3D scene view: dark mode a dark room with grey-blue squares, light mode a pale sky over a dark slate floor with
    // glowing lines every metre (a terrain the run sends keeps its own look)
    var DARK = ctx.theme === 'dark';
    if (DARK) { scene.background = new THREE.Color(0x0c1018); scene.fog = new THREE.Fog(0x0c1018, 12, 48); }
    else { scene.background = new THREE.Color(0xe3e7ed); scene.fog = new THREE.Fog(0xd9dee6, 30, 110); }
    var grid = new THREE.GridHelper(4, 16, DARK ? 0x4a5a78 : 0x888888, DARK ? 0x2a3448 : 0x555555); grid.rotation.x = Math.PI / 2; grid.material.transparent = true; grid.material.opacity = DARK ? 0.7 : 0.35; scene.add(grid);
    var bots = new THREE.Group(); scene.add(bots);          // the robots (drawn a second time upside down, as their reflection)
    var root = new THREE.Group(); bots.add(root);
    var sensorsG = new THREE.Group(); scene.add(sensorsG);
    var links = {}, jointObjs = [], target = new THREE.Vector3(0, 0, 0.9), orbit = { az: -0.9, el: 0.25, r: 3.2 };
    var groundG = new THREE.Group(); scene.add(groundG);
    var propsG = new THREE.Group(); scene.add(propsG); var PROPS = {};      // the scene's objects (a drive on a course)
    // Driving: where you ask the robot to go (blue) and where it goes (green), flat on the ground under it. Speed is the
    // length (1 m per m/s), turning an arc around it (longer the faster it turns, to the left counterclockwise).
    var aimG = new THREE.Group(); aimG.visible = false; scene.add(aimG);
    function aimArrow(color) {
      var m = new THREE.MeshBasicMaterial({ color: color, transparent: true, opacity: 0.9, depthTest: false, side: THREE.DoubleSide });
      var g = new THREE.Group(), shaft = new THREE.Mesh(new THREE.PlaneGeometry(1, 0.05), m), head = new THREE.Mesh(new THREE.CircleGeometry(0.1, 3), m), arc = new THREE.Mesh(new THREE.BufferGeometry(), m);
      head.rotation.z = 0;      // (a triangle pointing along +x)
      [g, shaft, head, arc].forEach(function (o) { o.renderOrder = 10; });
      g.add(shaft); g.add(head); aimG.add(g); aimG.add(arc);
      return { g: g, shaft: shaft, head: head, arc: arc, ang: null };
    }
    var AIM = { you: aimArrow(0x5c8dff), bot: aimArrow(0x22c55e), fn: null, hist: [], h0: null };
    function setAim(A, x, y, z, vx, vy, wz, r, yaw) {
      var sp = Math.hypot(vx, vy), len = Math.min(3, Math.max(0.25, sp));
      A.g.visible = sp > 0.04;
      if (A.g.visible) {
        A.g.position.set(x, y, z); A.g.rotation.set(0, 0, Math.atan2(vy, vx));
        A.shaft.scale.x = len - 0.12; A.shaft.position.x = (len - 0.12) / 2; A.head.position.x = len - 0.07;
      }
      var ang = Math.max(-2.8, Math.min(2.8, wz * 1.2));
      A.arc.visible = Math.abs(ang) > 0.06;
      if (A.arc.visible) {
        if (A.ang == null || Math.abs(A.ang - ang) > 0.02) { A.ang = ang; A.arc.geometry.dispose(); A.arc.geometry = new THREE.RingGeometry(r, r + 0.05, 48, 1, ang > 0 ? 0 : ang, Math.abs(ang)); }
        A.arc.position.set(x, y, z); A.arc.rotation.set(0, 0, yaw);
      }
    }
    var floor = null, floorZ = 0;
    {      // a glossy checkered floor (0.5 m squares) in every 3D view, reflecting the robots; it follows the robot in the live views, under the ground patch the run sends
      var fm;
      if (ctx.params.floor === 'squares') {      // (grey-blue squares only on request: the lined slate floor in light and dark mode)
        var cv = document.createElement('canvas'); cv.width = cv.height = 64; var g2 = cv.getContext('2d');
        g2.fillStyle = '#2b3548'; g2.fillRect(0, 0, 64, 64); g2.fillStyle = '#1c2433'; g2.fillRect(0, 0, 32, 32); g2.fillRect(32, 32, 32, 32);
        var tex = new THREE.CanvasTexture(cv); tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(120, 120);
        tex.anisotropy = renderer.capabilities.getMaxAnisotropy ? renderer.capabilities.getMaxAnisotropy() : 1;
        if (THREE.SRGBColorSpace) tex.colorSpace = THREE.SRGBColorSpace;
        fm = new THREE.MeshStandardMaterial({ map: tex, color: 0xffffff, roughness: 0.9, metalness: 0, transparent: true, opacity: 0.72, envMapIntensity: 0.25 });
      } else {
        // dark slate with thin white lines every metre, sharp at any distance (they fade where thinner than a pixel)
        fm = new THREE.MeshStandardMaterial({ color: 0x1f2531, roughness: 0.7, metalness: 0, transparent: true, opacity: 0.86, envMapIntensity: 0.12 });
        if (scene.environment) fm.envMap = scene.environment;
        fm.onBeforeCompile = function (sh) {
          sh.vertexShader = 'varying vec3 vFloorW;\n' + sh.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\nvFloorW = (modelMatrix * vec4(transformed, 1.0)).xyz;');
          sh.fragmentShader = 'varying vec3 vFloorW;\n' + sh.fragmentShader.replace('#include <opaque_fragment>',
            'vec2 gd = abs(fract(vFloorW.xy - 0.5) - 0.5);\n'
            + 'vec2 fw = max(fwidth(vFloorW.xy), vec2(1e-5));\n'
            + 'vec2 core = (1.0 - smoothstep(vec2(0.008) - fw * 0.75, vec2(0.008) + fw * 0.75, gd)) * min(vec2(1.0), 0.016 / fw);\n'
            + 'float far = 1.0 - smoothstep(0.06, 0.4, max(fw.x, fw.y));\n'
            + 'vec2 halo = exp(-gd / (0.02 + fw * 0.5)) * 0.07;\n'
            + 'float ln = max(core.x, core.y) + max(halo.x, halo.y) * far;\n'
            + 'float lit = clamp(dot(outgoingLight, vec3(0.299, 0.587, 0.114)) / max(1e-4, dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114))), 0.25, 1.0);\n'
            + 'outgoingLight += vec3(1.25) * ln * mix(0.25, 1.0, far) * lit;\n#include <opaque_fragment>');
        };
        fm.customProgramCacheKey = function () { return 'rl-lines-floor'; };
      }
      // the reflection: a blurred picture of the robots drawn upside down (MR, drawn just before), added where the floor
      // is seen through it, more at grazing angles; the floor itself is opaque
      (function (base) {
        fm.transparent = false; fm.opacity = 1;
        fm.onBeforeCompile = function (sh) {
          if (base) base(sh);
          sh.uniforms.tMirror = MR.U.tMirror; sh.uniforms.uRes = MR.U.uRes; sh.uniforms.uReflect = MR.U.uReflect;
          sh.fragmentShader = 'uniform sampler2D tMirror; uniform vec2 uRes; uniform float uReflect;\n' + sh.fragmentShader.replace('#include <opaque_fragment>',
            'vec4 mir = texture2D(tMirror, gl_FragCoord.xy / uRes);\n'
            + 'float fres = uReflect * (0.55 + 0.45 * pow(1.0 - clamp(abs(dot(normalize(vViewPosition), normal)), 0.0, 1.0), 4.0));\n'
            + 'outgoingLight = outgoingLight * (1.0 - fres * mir.a) + mir.rgb * fres * 0.75;\n#include <opaque_fragment>');
        };
        var key = fm.customProgramCacheKey ? fm.customProgramCacheKey() : 'rl-floor';
        fm.customProgramCacheKey = function () { return key + '-mirror'; };
      })(fm.onBeforeCompile);
      floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), fm);
      floor.receiveShadow = true;
      scene.add(floor); grid.visible = false;
    }
    var LV = { frames: [], playT: null, lastWall: 0, follow: true, yaw: 0, ready: false, delay: 0.6, gaps: [], lastIn: 0, focus: 0, replay: null };
    var crowdArr = [], lastRJ = null;      // the other robots of a training (robot 0 is root)
    function place() {
      camera.position.set(target.x + orbit.r * Math.cos(orbit.el) * Math.cos(orbit.az), target.y + orbit.r * Math.cos(orbit.el) * Math.sin(orbit.az), target.z + orbit.r * Math.sin(orbit.el));
      camera.lookAt(target);
    }
    place();
    // the follow camera of the live view: behind the robot (its smoothed heading LV.yaw), turned by the mouse (orbit)
    function followCam() {
      var az = LV.yaw + Math.PI + (orbit.az + 0.9);
      camera.position.set(target.x + orbit.r * Math.cos(orbit.el) * Math.cos(az), target.y + orbit.r * Math.cos(orbit.el) * Math.sin(az), target.z + orbit.r * Math.sin(orbit.el));
      camera.lookAt(target);
    }
    var drag = null;
    renderer.domElement.addEventListener('pointerdown', function (e) { drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey }; renderer.domElement.setPointerCapture(e.pointerId); });
    renderer.domElement.addEventListener('pointermove', function (e) {
      if (!drag) return;
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
      if (live && LV.follow && !drag.pan) { orbit.az -= dx * 0.008; orbit.el = Math.max(-0.1, Math.min(1.3, orbit.el + dy * 0.006)); followCam(); return; }
      if (drag.pan) { var s = orbit.r * 0.0015; target.x += (-dx * Math.sin(orbit.az) - 0) * s * -1; target.y += dx * Math.cos(orbit.az) * s * -1; target.z += dy * s; }
      else { orbit.az -= dx * 0.008; orbit.el = Math.max(-0.2, Math.min(1.4, orbit.el + dy * 0.006)); }
      place();
    });
    renderer.domElement.addEventListener('pointerup', function () { drag = null; });
    renderer.domElement.addEventListener('contextmenu', function (e) { e.preventDefault(); });
    renderer.domElement.addEventListener('wheel', function (e) { e.preventDefault(); orbit.r = Math.max(0.6, Math.min(12, orbit.r * (1 + Math.sign(e.deltaY) * 0.1))); place(); }, { passive: false });
    function resize() {
      var w = box.clientWidth, h = box.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
    }
    // the floor reflects the robots: they are drawn first mirrored under it (fainter), then the scene with the glossy,
    // slightly see-through floor over them; on a terrain (an uneven ground) there is no mirror
    var mirror = !!floor;
    function frame() {
      requestAnimationFrame(frame);
      if (!box.isConnected || !box.clientWidth || !box.clientHeight || document.hidden) return;   // (off screen: nothing to draw)
      resize(); if (live) playStep();
      sun.position.set(target.x + 2.5, target.y - 3.5, target.z + 5); sun.target.position.copy(target);
      var refl = mirror && floor && floor.visible && !groundG.children.length && bots.children.some(function (b) { return b.visible && b.children.length; });
      MR.U.uReflect.value = refl ? 0.3 : 0;
      if (refl) {
        // the robots upside down under the floor, into a half-size picture (no floor, ground, sensors or background), blurred
        renderer.getDrawingBufferSize(MR.size); MR.U.uRes.value.copy(MR.size);
        var w2 = Math.max(2, Math.round(MR.size.x / 2)), h2 = Math.max(2, Math.round(MR.size.y / 2));
        if (!MR.a) { MR.a = new THREE.WebGLRenderTarget(w2, h2, { type: THREE.HalfFloatType }); MR.b = new THREE.WebGLRenderTarget(w2, h2, { type: THREE.HalfFloatType }); }
        else if (MR.a.width !== w2 || MR.a.height !== h2) { MR.a.setSize(w2, h2); MR.b.setSize(w2, h2); }
        var vis = [floor.visible, grid.visible, groundG.visible, sensorsG.visible, propsG.visible, aimG.visible], bgd = scene.background, fogd = scene.fog;
        var cc = renderer.getClearColor(new THREE.Color()), ca = renderer.getClearAlpha(), su = renderer.shadowMap.autoUpdate;
        floor.visible = grid.visible = groundG.visible = sensorsG.visible = propsG.visible = aimG.visible = false; scene.background = null; scene.fog = null;
        bots.scale.z = -1; bots.position.z = 2 * floorZ; renderer.shadowMap.autoUpdate = false;
        renderer.setRenderTarget(MR.a); renderer.setClearColor(0x000000, 0); renderer.clear(); renderer.render(scene, camera);
        bots.scale.z = 1; bots.position.z = 0; renderer.shadowMap.autoUpdate = su;
        floor.visible = vis[0]; grid.visible = vis[1]; groundG.visible = vis[2]; sensorsG.visible = vis[3]; propsG.visible = vis[4]; aimG.visible = vis[5]; scene.background = bgd; scene.fog = fogd;
        var px = 1 / MR.a.width, py = 1 / MR.a.height;
        [0.4, 0.8].forEach(function (st) {
          BLUR.uniforms.tDiffuse.value = MR.a.texture; BLUR.uniforms.uDir.value.set(px * st, 0); renderer.setRenderTarget(MR.b); renderer.render(BQ, BCAM);
          BLUR.uniforms.tDiffuse.value = MR.b.texture; BLUR.uniforms.uDir.value.set(0, py * st); renderer.setRenderTarget(MR.a); renderer.render(BQ, BCAM);
        });
        MR.U.tMirror.value = MR.a.texture;
        renderer.setRenderTarget(null); renderer.setClearColor(cc, ca);
      }
      renderer.render(scene, camera);
    }
    // live poses: frames [t, x, y, z, qx, qy, qz, qw, joint angles...] played smoothly a little behind the latest
    function playStep() {
      var F = LV.frames, now = performance.now() / 1000;
      if (!F.length || !jointObjs.length) { LV.lastWall = now; return; }
      var last = F[F.length - 1][0], dtw = Math.min(0.25, now - (LV.lastWall || now)); LV.lastWall = now;
      // poses come in bunches (as fast as the worker's messages reach the page): play far enough behind the latest that the
      // next bunch arrives before the last one is used up, a little faster or slower to keep that distance
      if (LV.replay) LV.playT = F[0][0] + ((now - LV.replay.start) % LV.replay.len);    // a recording: from its start, again and again
      else {
        var lag = last - (LV.playT == null ? last : LV.playT);
        if (LV.playT == null || lag > LV.delay + 1.5 || LV.playT > last) LV.playT = Math.max(F[0][0], last - LV.delay);
        else LV.playT = Math.min(last, LV.playT + dtw * (lag > LV.delay + 0.25 ? 1.12 : lag < LV.delay * 0.5 ? 0.88 : 1));
      }
      var i = 0; while (i < F.length - 2 && F[i + 1][0] < LV.playT) i++;
      if (LV.replay && F[i][0] > LV.playT) i = 0;
      var a = F[i], b = F[Math.min(i + 1, F.length - 1)], u = b[0] > a[0] ? Math.max(0, Math.min(1, (LV.playT - a[0]) / (b[0] - a[0]))) : 0;
      if (i > 200 && !LV.replay) LV.frames = F.slice(i - 2);
      // one robot ([t, x y z, qx qy qz qw, joints…]), or several ([t, [the same] per robot]: a training's robots)
      var many = Array.isArray(a[1]), bots = [{ g: root, joints: jointObjs }].concat(crowdArr);
      var pose = function (R, A, B) {
        var L = function (k) { return A[k] + ((B[k] != null ? B[k] : A[k]) - A[k]) * u; };
        R.g.position.set(L(0), L(1), L(2));
        var qa = new THREE.Quaternion(A[3], A[4], A[5], A[6]), qb = new THREE.Quaternion(B[3], B[4], B[5], B[6]);
        R.g.quaternion.copy(qa.slerp(qb, u));
        for (var j = 0; j < R.joints.length; j++) { var J = R.joints[j]; if (J && J.axis && A[7 + j] != null) J.turn.quaternion.setFromAxisAngle(J.axis, L(7 + j)); }
      };
      if (many) {
        for (var k = 0; k < bots.length; k++) { var fk = (LV.focus + k) % bots.length; if (a[1 + fk]) { bots[k].g.visible = true; pose(bots[k], a[1 + fk], b[1 + fk] || a[1 + fk]); } else bots[k].g.visible = false; }
      } else { pose(bots[0], a.slice(1), b.slice(1)); for (var k2 = 1; k2 < bots.length; k2++) bots[k2].g.visible = false; }
      if (floor) floor.position.set(Math.round(root.position.x), Math.round(root.position.y), floorZ);
      var e = new THREE.Euler().setFromQuaternion(root.quaternion, 'ZYX'), yaw = e.z;
      var dy = Math.atan2(Math.sin(yaw - LV.yaw), Math.cos(yaw - LV.yaw)); LV.yaw += dy * Math.min(1, dtw * 2.5);
      if (AIM.fn && !LV.replay && !many) {
        // what is asked now, and what the robot shown does (from its last 0.4 s of motion), at its feet
        var Hh = AIM.hist; if (Hh.length && (LV.playT < Hh[Hh.length - 1][0] || LV.playT - Hh[Hh.length - 1][0] > 1)) Hh.length = 0;
        Hh.push([LV.playT, root.position.x, root.position.y, yaw]); while (Hh.length > 2 && LV.playT - Hh[0][0] > 0.4) Hh.shift();
        if (AIM.h0 == null) AIM.h0 = root.position.z;
        var zA = root.position.z - AIM.h0 + 0.03, c = AIM.fn(), cy = Math.cos(yaw), sy = Math.sin(yaw), h0 = Hh[0], dtp = LV.playT - h0[0];
        setAim(AIM.you, root.position.x, root.position.y, zA, c[0] * cy - c[1] * sy, c[0] * sy + c[1] * cy, c[2], 0.42, yaw);
        if (dtp > 0.15) setAim(AIM.bot, root.position.x, root.position.y, zA + 0.005, (root.position.x - h0[1]) / dtp, (root.position.y - h0[2]) / dtp, Math.atan2(Math.sin(yaw - h0[3]), Math.cos(yaw - h0[3])) / dtp, 0.52, yaw);
        aimG.visible = true;
      }
      if (LV.follow) {
        var tg = new THREE.Vector3(root.position.x, root.position.y, root.position.z - 0.15);
        if (target.distanceTo(tg) > 4) { target.copy(tg); LV.yaw = yaw; } else target.lerp(tg, Math.min(1, dtw * 6));      // (far: jump there)
        followCam();
      }
    }
    // the scene's objects a drive sends: each its GLB from the project's files (y up, turned to z up), where it stands; its
    // collision boxes when the GLB is not there
    function setProps(list) {
      while (propsG.children.length) propsG.remove(propsG.children[0]);
      PROPS = {};
      (list || []).forEach(function (p) {
        var g = new THREE.Group(); g.position.set(p.pos[0], p.pos[1], p.pos[2]); g.quaternion.set(p.quat[0], p.quat[1], p.quat[2], p.quat[3]);
        propsG.add(g); PROPS[p.id] = g;
        var a = p.model ? ctx.assets.find([p.model, folder + '/models/' + p.model]) : null, A = THREE.addons || {};
        var fallback = function () { propBoxes(g, p.boxes); };
        if (!a || !A.GLTFLoader) { fallback(); return; }
        ctx.assets.buffer(a).then(function (buf) {
          new A.GLTFLoader().parse(buf, '', function (gl) {
            var m = gl.scene; m.rotation.x = Math.PI / 2;
            m.traverse(function (o) { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
            if (PROPS[p.id] === g) g.add(m);
          }, fallback);
        }, fallback);
      });
    }
    function propBoxes(g, list) {
      var mat = new THREE.MeshStandardMaterial({ color: 0x8a8f98, roughness: 0.75, metalness: 0.05 });
      (list || []).forEach(function (b) { var m = new THREE.Mesh(new THREE.BoxGeometry(b[3] * 2, b[4] * 2, b[5] * 2), mat); m.position.set(b[0], b[1], b[2]); m.castShadow = m.receiveShadow = true; g.add(m); });
    }
    function moveProps(rows) { (rows || []).forEach(function (r) { var g = PROPS[r[0]]; if (g) { g.position.set(r[1], r[2], r[3]); g.quaternion.set(r[4], r[5], r[6], r[7]); } }); }
    // the ground around the robot: heights (cm) on a square grid
    function setGround(gp) {
      while (groundG.children.length) { var c0 = groundG.children[0]; groundG.remove(c0); if (c0.geometry) c0.geometry.dispose(); }
      if (!gp) { grid.visible = !floor; floorZ = 0; if (floor) { floor.position.z = 0; floor.material.transparent = false; floor.material.opacity = 1; floor.material.needsUpdate = true; } return; }
      grid.visible = false;
      var n = gp.nx || gp.n, ny = gp.ny || gp.n, pos = new Float32Array(n * ny * 3), col = new Float32Array(n * ny * 3), idx = [];
      var lo = Infinity, hi = -Infinity;
      for (var k = 0; k < n * ny; k++) { lo = Math.min(lo, gp.cm[k]); hi = Math.max(hi, gp.cm[k]); }
      floorZ = lo / 100 - 0.02; if (floor) floor.position.z = floorZ;
      for (var y = 0; y < ny; y++) for (var x = 0; x < n; x++) {
        var k2 = y * n + x, h = gp.cm[k2] / 100, sh = hi > lo ? (gp.cm[k2] - lo) / (hi - lo) : 0.5;
        pos[3 * k2] = gp.x0 + x * gp.res; pos[3 * k2 + 1] = gp.y0 + y * gp.res; pos[3 * k2 + 2] = h;
        var chk = ((Math.floor((gp.x0 + x * gp.res) / 0.5) + Math.floor((gp.y0 + y * gp.res) / 0.5)) & 1) ? 0.035 : 0;
        col[3 * k2] = 0.3 + 0.16 * sh + chk; col[3 * k2 + 1] = 0.32 + 0.16 * sh + chk; col[3 * k2 + 2] = 0.37 + 0.16 * sh + chk;      // the floor's tones, lighter higher up
      }
      idx = new Uint32Array((n - 1) * (ny - 1) * 6); var w = 0;
      for (var y2 = 0; y2 < ny - 1; y2++) for (var x2 = 0; x2 < n - 1; x2++) { var q = y2 * n + x2; idx[w++] = q; idx[w++] = q + 1; idx[w++] = q + n; idx[w++] = q + 1; idx[w++] = q + n + 1; idx[w++] = q + n; }
      var geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('color', new THREE.BufferAttribute(col, 3)); geo.setIndex(new THREE.BufferAttribute(idx, 1)); geo.computeVertexNormals();
      var gm = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.85, metalness: 0 })); gm.receiveShadow = true; groundG.add(gm);
      if (floor) { floor.material.transparent = false; floor.material.opacity = 1; floor.material.needsUpdate = true; }
    }
    requestAnimationFrame(frame);
    function rpyQuat(r) { return new THREE.Quaternion().setFromEuler(new THREE.Euler(r[0] || 0, r[1] || 0, r[2] || 0, 'ZYX')); }
    function buildRobot(rj, pose) {      // another robot like the first (a training's robots): its group and joints
      var g = new THREE.Group(), saveL = links, saveJ = jointObjs, saveR = root;
      root = g; setRobot(rj, pose, true); var out = { g: g, joints: jointObjs };
      root = saveR; links = saveL; jointObjs = saveJ;
      return out;
    }
    function setCrowd(n) {
      crowdArr.forEach(function (c) { bots.remove(c.g); }); crowdArr = [];
      if (!lastRJ) return;
      for (var i = 1; i < n; i++) { var c = buildRobot(lastRJ.rj, lastRJ.pose); c.g.visible = false; bots.add(c.g); crowdArr.push(c); }
    }
    function setRobot(rj, pose, other) {
      if (!other) lastRJ = { rj: rj, pose: pose };
      while (root.children.length) root.remove(root.children[0]);
      links = {}; jointObjs = [];
      // the robot's own colours (its model's materials), as painted shells and dark metal parts under the room's light
      // (a part's own finish when its model gives one: metalness, roughness, clearcoat, and a light on it: emissive)
      var mats = {}, mat = function (p) {
        var c = p.color != null ? p.color : 0xcfd3d8, key = [c, p.metalness, p.roughness, p.clearcoat, p.emissive, p.emissive_intensity].join('|');
        if (mats[key]) return mats[key];
        var col = new THREE.Color(c), hsl = {}; col.getHSL(hsl);
        var dark = hsl.l < 0.35;
        return (mats[key] = new THREE.MeshPhysicalMaterial({ color: col, metalness: p.metalness != null ? +p.metalness : (dark ? 0.55 : 0.05), roughness: p.roughness != null ? +p.roughness : (dark ? 0.38 : 0.32),
          clearcoat: p.clearcoat != null ? +p.clearcoat : (dark ? 0.2 : 0.6), clearcoatRoughness: 0.25, envMapIntensity: 1.0,
          emissive: p.emissive != null ? new THREE.Color(p.emissive) : new THREE.Color(0), emissiveIntensity: p.emissive != null ? (p.emissive_intensity != null ? +p.emissive_intensity : 2) : 1 }));
      };
      function linkObj(L) {
        var g = new THREE.Group();
        ((L && L.parts) || []).forEach(function (p) {
          var geo = new THREE.BufferGeometry();
          geo.setAttribute('position', new THREE.Float32BufferAttribute(p.v, 3)); geo.setIndex(p.f); geo.computeVertexNormals();
          var me = new THREE.Mesh(geo, mat(p)); me.castShadow = p.emissive == null; me.receiveShadow = true; g.add(me);
        });
        return g;
      }
      var base = linkObj(rj.links[0]); root.add(base); links.base = base;
      (rj.joints || []).forEach(function (j, i) {
        var parent = links[j.parent] || base;
        var jf = new THREE.Group(); jf.position.set(j.xyz[0], j.xyz[1], j.xyz[2]); jf.quaternion.copy(rpyQuat(j.rpy || [0, 0, 0]));
        var turn = new THREE.Group(); jf.add(turn);
        var ang = pose && pose[j.name] != null ? pose[j.name] : 0;
        if (j.type === 'revolute' && j.axis) turn.quaternion.setFromAxisAngle(new THREE.Vector3(j.axis[0], j.axis[1], j.axis[2]).normalize(), ang);
        jointObjs.push(j.type === 'revolute' && j.axis ? { turn: turn, axis: new THREE.Vector3(j.axis[0], j.axis[1], j.axis[2]).normalize() } : null);
        turn.add(linkObj(rj.links[i + 1]));
        parent.add(jf);
        links[j.name] = turn;
      });
      root.position.set(0, 0, 0);
      root.updateMatrixWorld(true);
      var bb = new THREE.Box3().setFromObject(root);
      root.position.z = -bb.min.z;
      root.updateMatrixWorld(true);
      bb.setFromObject(root);
      if (other) return;
      target.set(0, 0, (bb.max.z + bb.min.z) / 2 + (live ? 0.15 : -0.12)); if (!live) orbit.r = Math.max(2.4, (bb.max.z - bb.min.z) * 2.5); else orbit.r = Math.max(4, (bb.max.z - bb.min.z) * 3.6); place();      // (the whole robot with its reflection under it)
    }
    function frustum(hf, vf, near, far, color, op) {
      var g = new THREE.Group(), th = Math.tan(hf / 2), tv = Math.tan(vf / 2);
      var pts = function (d) { return [[-th * d, -tv * d, d], [th * d, -tv * d, d], [th * d, tv * d, d], [-th * d, tv * d, d]]; };
      var a = pts(near), b = pts(far), V3 = function (p) { return new THREE.Vector3(p[0], p[1], p[2]); };
      var lines = [];
      for (var i = 0; i < 4; i++) { lines.push(V3(a[i]), V3(a[(i + 1) % 4]), V3(b[i]), V3(b[(i + 1) % 4]), V3([0, 0, 0]), V3(b[i])); }
      var lg = new THREE.BufferGeometry().setFromPoints(lines);
      g.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: color, transparent: true, opacity: op, depthTest: false })));
      var fg = new THREE.BufferGeometry();
      fg.setAttribute('position', new THREE.Float32BufferAttribute([].concat.apply([], b), 3)); fg.setIndex([0, 1, 2, 0, 2, 3]);
      g.add(new THREE.Mesh(fg, new THREE.MeshBasicMaterial({ color: color, transparent: true, opacity: op * 0.18, side: THREE.DoubleSide, depthWrite: false })));
      return g;
    }
    function lidarShell(e0, e1, r, color, op) {
      var g = new THREE.Group(), seg = 48, rows = [e0, e1], pos = [];
      rows.forEach(function (e) { for (var i = 0; i < seg; i++) { var a0 = 2 * Math.PI * i / seg, a1 = 2 * Math.PI * (i + 1) / seg; pos.push(r * Math.cos(e) * Math.cos(a0), r * Math.cos(e) * Math.sin(a0), r * Math.sin(e), r * Math.cos(e) * Math.cos(a1), r * Math.cos(e) * Math.sin(a1), r * Math.sin(e)); } });
      for (var i = 0; i < 12; i++) { var a = 2 * Math.PI * i / 12; rows.forEach(function (e) { pos.push(0, 0, 0, r * Math.cos(e) * Math.cos(a), r * Math.cos(e) * Math.sin(a), r * Math.sin(e)); }); }
      var lg = new THREE.BufferGeometry(); lg.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.add(new THREE.LineSegments(lg, new THREE.LineBasicMaterial({ color: color, transparent: true, opacity: op, depthTest: false })));
      return g;
    }
    function setSensors(list, selected) {
      while (sensorsG.children.length) sensorsG.remove(sensorsG.children[0]);
      root.updateMatrixWorld(true);
      var where = [];
      (list || []).forEach(function (s) {
        if (!s.mount || !s.mount.link) return;
        var host = links[s.mount.link + '_fixed'] || links[s.mount.link] || null;
        if (!host) { where.push(s.id + ': its link ' + s.mount.link + ' is not in the 3D model'); return; }
        var T = SENSOR_TYPES[s.type] || { color: 0xffffff }, on = s.id === selected, op = on ? 0.95 : 0.35;
        var g = new THREE.Group();
        host.matrixWorld.decompose(g.position, g.quaternion, g.scale); g.scale.set(1, 1, 1);
        if (s.mount.pos) g.position.add(new THREE.Vector3(s.mount.pos[0], s.mount.pos[1], s.mount.pos[2]).applyQuaternion(g.quaternion));
        if (s.mount.rpy) g.quaternion.multiply(rpyQuat(s.mount.rpy));
        var ax = new THREE.AxesHelper(on ? 0.12 : 0.06); ax.material.depthTest = false; ax.renderOrder = 2; g.add(ax);
        var dot = new THREE.Mesh(new THREE.SphereGeometry(on ? 0.024 : 0.016, 16, 12), new THREE.MeshBasicMaterial({ color: T.color, depthTest: false })); dot.renderOrder = 3; g.add(dot);
        var deg = Math.PI / 180;
        if (!on) { sensorsG.add(g); return; }
        if (s.type === 'depth_camera' || s.type === 'camera') {
          var f = s.fov_deg || [87, 58], rg = s.range_m || [0.3, 3];
          g.add(frustum(f[0] * deg, f[1] * deg, rg[0], Math.min(rg[1], 2.2), T.color, op));
        } else if (s.type === 'lidar') {
          var el = s.elevation_deg || [-(s.fov_deg || [360, 59])[1] / 2, (s.fov_deg || [360, 59])[1] / 2];
          g.add(lidarShell(el[0] * deg, el[1] * deg, 1.4, T.color, op));
        }
        sensorsG.add(g);
      });
      cap.textContent = where.length ? where.join(' · ') : 'Drag to turn · shift-drag to move · wheel to zoom';
    }
    return { el: box, cap: cap, setRobot: function (rj) { setRobot(rj, defaultPose(rj)); }, setSensors: setSensors, attach: function (p) { if (box.parentNode !== p) p.appendChild(box); if (floor && !scene.fog) { try { var bg = getComputedStyle(p).backgroundColor; if (bg && !/rgba\(0, 0, 0, 0\)|transparent/.test(bg)) scene.fog = new THREE.Fog(new THREE.Color(bg.replace(/rgba\((\d+), (\d+), (\d+).*/, 'rgb($1, $2, $3)')), 14, 55); } catch (e) { } } resize(); },
      play: function (frames) {
        var now = performance.now() / 1000;
        if (LV.lastIn) { LV.gaps.push(now - LV.lastIn); if (LV.gaps.length > 8) LV.gaps.shift(); LV.delay = Math.max(0.35, Math.min(2.5, Math.max.apply(null, LV.gaps) * 1.15 + 0.1)); }
        LV.lastIn = now;
        Array.prototype.push.apply(LV.frames, frames); if (LV.frames.length > 1500) LV.frames = LV.frames.slice(-1000);
      },
      delay: function () { return LV.delay; },
      crowd: function (n) { setCrowd(Math.max(1, n | 0)); },
      playMany: function (frames, focus) {
        if (LV.replay) { LV.replay = null; LV.frames = []; LV.playT = null; }
        if (focus != null) LV.focus = focus;
        var now = performance.now() / 1000;
        if (LV.lastIn) { LV.gaps.push(now - LV.lastIn); if (LV.gaps.length > 8) LV.gaps.shift(); LV.delay = Math.max(0.35, Math.min(2.5, Math.max.apply(null, LV.gaps) * 1.15 + 0.1)); }
        LV.lastIn = now;
        Array.prototype.push.apply(LV.frames, frames); if (LV.frames.length > 1500) LV.frames = LV.frames.slice(-1000);
      },
      playAt: function (frames) { LV.frames = frames.slice(); LV.playT = null; LV.replay = { start: performance.now() / 1000, len: Math.max(0.1, frames.length ? frames[frames.length - 1][0] - frames[0][0] : 1) }; },
      focus: function (i) { LV.focus = i | 0; },
      setGround: setGround, setProps: setProps, moveProps: moveProps, aim: function (fn) { AIM.fn = fn; },
      // a training's terrain (the mesh Check writes, z up): instead of the floor
      setTerrain: function (m) {
        while (groundG.children.length) { var c0 = groundG.children[0]; groundG.remove(c0); if (c0.geometry) c0.geometry.dispose(); }
        if (m) { groundG.add(m); grid.visible = false; }
        if (floor) floor.visible = !m;
      },
      follow: function (on) { LV.follow = !!on; if (on) { orbit.az = -0.9; orbit.el = 0.36; orbit.r = 6; } },
      // the follow camera's places: behind, beside (left or right), or above and behind (the gamepad's d-pad)
      view: function (k) { LV.follow = true; var V = { follow: [-0.9, 0.36, 6], left: [-0.9 - Math.PI / 2, 0.16, 5], right: [-0.9 + Math.PI / 2, 0.16, 5], overview: [-0.9, 1.15, 11] }[k] || [-0.9, 0.36, 6]; orbit.az = V[0]; orbit.el = V[1]; orbit.r = V[2]; },
      clear: function () { LV.frames = []; LV.playT = null; LV.gaps = []; LV.lastIn = 0; LV.delay = 0.6; LV.replay = null; setGround(null); setProps(null); AIM.hist = []; AIM.h0 = null; aimG.visible = false; }, hasRobot: function () { return jointObjs.length > 0; } };
  }
  var V = makeViewer(false), TV = null;
  function testViewer() {
    if (!TV) { TV = makeViewer(true); TV.follow(true); TV.aim(aimNow); if (S.robotView) TV.setRobot(S.robotView); }
    return TV;
  }
  // The Training tab's 3D view: the robots learning now (their poses come a few times a second on channel robots), on
  // the scenario's terrain, the camera following the first of them.
  var TRV = null, TRN = { n: 0, crowd: 0, terrain: null };
  function trainViewer() {
    if (!TRV) { TRV = makeViewer(true); TRV.follow(true); if (S.robotView) TRV.setRobot(S.robotView); }
    return TRV;
  }
  function ingestTrain() {
    if (!S.robotView) return;      // (the poses wait for the robot's model)
    var inp = ctx.input(ctx.ports()[0] || 'data') || { stream: [] }, st = inp.stream || [], fr = [], n = 0;
    if (st.length < TRN.n) TRN.n = 0;
    var driving = S.drv.phase === 'live' || S.drv.phase === 'starting';      // (a drive: the Test tab shows its robot)
    for (var i = TRN.n; i < st.length && !driving; i++) {
      var it = st[i]; if (!it || it.channel !== 'robots' || !it.data || !Array.isArray(it.data.list) || !it.data.list.length) continue;
      var l = it.data.list; n = l.length;
      fr.push([+it.t || i].concat(l.map(function (r) { return (r.pos || [0, 0, 0]).concat(r.quat || [0, 0, 0, 1], r.q || []); })));
    }
    TRN.n = st.length;
    if (!fr.length) return;
    var v = trainViewer();
    if (n !== TRN.crowd && S.robotView) { TRN.crowd = n; v.crowd(n); }
    v.playMany(fr, 0);
  }
  // a scenario's objects (its scene items: marketplace props), drawn from their GLB where the scenario puts them
  function propsOf(n) {
    return (get(S.tasks[n] || {}, 'scene.items') || []).filter(function (it) { return it && it.kind === 'prop' && /\.prop\.json$/i.test(it.model || ''); }).map(function (it, i) {
      var r = (it.rpy_deg || [0, 0, 0]).map(function (d) { return (+d || 0) * Math.PI / 180; }), q = new THREE.Quaternion().setFromEuler(new THREE.Euler(r[0], r[1], r[2], 'ZYX'));
      var p = (it.position || [0, 0, 0]).concat([0, 0, 0]).slice(0, 3).map(Number);
      return { id: i, model: String(it.model).replace(/\.prop\.json$/i, '.glb'), pos: p, quat: [q.x, q.y, q.z, q.w], boxes: [] };
    });
  }
  function trainTerrain(n) {
    if (TRN.terrain === n) return;
    TRN.terrain = n;
    trainViewer().setProps(propsOf(n));
    var a = ctx.assets.find([folder + '/view/' + n + '.terrain.ply']), A = THREE && THREE.addons || {};
    if (!a || !A.PLYLoader) { trainViewer().setTerrain(null); return; }
    ctx.assets.buffer(a).then(function (buf) {
      if (TRN.terrain !== n) return;
      var geo = new A.PLYLoader().parse(buf); if (!geo.attributes.normal) geo.computeVertexNormals();
      var m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: geo.attributes.color ? 0xffffff : 0x8b93a1, vertexColors: !!geo.attributes.color, roughness: 0.85, metalness: 0 }));
      m.receiveShadow = true; m.castShadow = false;
      trainViewer().setTerrain(m);
    }, function () { });
  }
  // the default pose, joint by joint, from the profile's patterns (group names or regular expressions)
  function defaultPose(rj) {
    var out = {}, pr = S.profile || {}, groups = pr.joint_groups || {};
    Object.keys(pr.default_pose || {}).forEach(function (k) {
      var pat; try { pat = new RegExp('^(?:' + (groups[k] || k) + ')$'); } catch (e) { return; }
      (rj.joints || []).forEach(function (j) { if (j.type === 'revolute' && pat.test(j.name)) out[j.name] = +pr.default_pose[k]; });
    });
    return out;
  }
  function paintSensorsInView() { V.setSensors(S.profile ? S.profile.sensors : [], S.robotSub === 'sensors' ? S.sensor : null); }

  // ── the JSON editor (CodeMirror when the frame offers it, else a plain one with line numbers) ────────────────────
  var CMlib = null;
  if (ctx.load) ctx.load('codemirror').then(function (cm) { CMlib = cm || window.CM; if (S.tab === 'robot' && S.robotSub === 'json' || S.tab === 'scen' && S.scenSub === 'json') paintBody(); }, function () { });
  function jsonEditor(host, text, onValid, msgEl) {
    function check(t) {
      try { var v = JSON.parse(t); msgEl.innerHTML = '<span style="color:var(--good)">Valid JSON</span> · changes apply as you type; Save keeps them.'; onValid(v); }
      catch (e) {
        var m = /position (\d+)/.exec(e.message), where = '';
        if (m) { var pos = +m[1], pre = t.slice(0, pos), ln = pre.split('\n').length, col = pos - pre.lastIndexOf('\n'); where = ' (line ' + ln + ', column ' + col + ')'; }
        msgEl.innerHTML = '<span style="color:var(--bad)">Not valid JSON yet' + esc(where) + ':</span> ' + esc(e.message.replace(/ in JSON at position \d+.*/, ''));
      }
    }
    var CM = CMlib || window.CM;
    if (CM && CM.EditorView) {
      var ext = [CM.basicSetup, CM.json(), CM.EditorView.updateListener.of(function (u) { if (u.docChanged) check(u.state.doc.toString()); })];
      if (CM.linter && CM.lintGutter) ext.push(CM.lintGutter(), CM.linter(function (view) { try { JSON.parse(view.state.doc.toString()); return []; } catch (e) { var m = /position (\d+)/.exec(e.message), p = m ? Math.min(+m[1], view.state.doc.length) : 0; return [{ from: p, to: Math.min(p + 1, view.state.doc.length), severity: 'error', message: e.message }]; } }));
      if (ctx.theme === 'dark' && CM.oneDark) ext.push(CM.oneDark);
      new CM.EditorView({ state: CM.EditorState.create({ doc: text, extensions: ext }), parent: host });
    } else {
      host.innerHTML = '<div class="rl-fallback"><pre></pre><textarea spellcheck="false"></textarea></div>';
      var ta = host.querySelector('textarea'), gut = host.querySelector('pre');
      var nums = function () { var n = ta.value.split('\n').length, s = ''; for (var i = 1; i <= n; i++) s += i + '\n'; gut.textContent = s; };
      ta.value = text; nums();
      ta.addEventListener('input', function () { nums(); check(ta.value); });
      ta.addEventListener('scroll', function () { gut.scrollTop = ta.scrollTop; });
      ta.addEventListener('keydown', function (e) { if (e.key === 'Tab') { e.preventDefault(); var s = ta.selectionStart; ta.value = ta.value.slice(0, s) + '  ' + ta.value.slice(ta.selectionEnd); ta.selectionStart = ta.selectionEnd = s + 2; nums(); check(ta.value); } });
    }
    check(text);
  }

  // ── forms: inputs bound to a path of an object ──────────────────────────────────────────────────────────────────
  function num(path, step, w) { return '<input type="number" class="viz-in rl-num" data-p="' + path + '" step="' + (step || 'any') + '"' + (w ? ' style="width:' + w + 'px"' : '') + '>'; }
  function txt(path, w) { return '<input class="viz-in" data-p="' + path + '" style="width:' + (w || 220) + 'px">'; }
  function pair(path, step) { return '<span class="rl-pair">' + num(path + '.0', step) + '<span class="viz-muted">to</span>' + num(path + '.1', step) + '</span>'; }
  function field(label, html, help) { return '<label>' + esc(label) + '</label><div>' + html + (help ? ' <span class="viz-small viz-muted">' + esc(help) + '</span>' : '') + '</div>'; }
  function bind(el, obj, after) {
    el.querySelectorAll('[data-p]').forEach(function (inp) {
      var p = inp.getAttribute('data-p'), v = get(obj, p);
      if (inp.getAttribute('data-bool')) { inp.checked = !!v; inp.onchange = function () { set(obj, p, inp.checked); after(); }; return; }
      if (inp.getAttribute('data-list')) { inp.value = Array.isArray(v) ? v.join(', ') : (v == null ? '' : v); inp.oninput = function () { set(obj, p, inp.value.split(',').map(function (s) { return s.trim(); }).filter(Boolean)); after(); }; return; }
      inp.value = v == null ? '' : v;
      inp.oninput = function () { var x = inp.type === 'number' ? (inp.value === '' ? undefined : +inp.value) : inp.value; set(obj, p, x); after(); };
    });
  }
  function changed() { paintHead(); }

  // ── header ──────────────────────────────────────────────────────────────────────────────────────────────────────
  function paintHead() {
    ctx.el.querySelectorAll('.rl-tabs [data-tab]').forEach(function (b) {
      var t = b.getAttribute('data-tab');
      b.className = S.tab === t ? 'on' : '';
      var d = t === 'robot' ? profileDirty() || motorsDirty().length > 0 : t === 'scen' ? S.order.some(dirty) : false;
      b.innerHTML = { robot: 'Robot', scen: 'Scenarios', train: 'Training', test: 'Test', settings: 'Settings' }[t] + (d ? '<span class="rl-dot" title="changes not saved"></span>' : '');
    });
    var r = ctx.run, busy = r.active || S.busy, n = changes();
    $('.rl-save').textContent = n ? 'Save ' + n + ' change' + (n === 1 ? '' : 's') : 'Save';
    $('.rl-save').disabled = busy || !n;
    $('.rl-check').disabled = busy;
    var L = r.active ? liveNow() : null;
    var D = S.drv, driving = r.active && (D.phase === 'starting' || D.phase === 'live');
    $('.rl-train').innerHTML = L ? spin() + 'Training ' + esc(L.name) + ' · ' + Math.floor(L.done) + '/' + L.total + ' min' : driving ? spin() + 'Driving' : r.active ? spin() + 'Run #' + r.id + '…' : 'Training';
    var m = S.msg || (r.active && !L ? (r.status === 'queued' ? 'Waiting for a worker…' : '') : '');
    $('.rl-msg').innerHTML = (busy && m ? spin() : '') + esc(m);
  }
  ctx.el.querySelectorAll('.rl-tabs [data-tab]').forEach(function (b) { b.onclick = function () { S.tab = b.getAttribute('data-tab'); remember(); paintAll(); }; });

  // ── body by tab ─────────────────────────────────────────────────────────────────────────────────────────────────
  function paintBody() {
    var body = $('.rl-body');
    if (S.tab === 'robot') return paintRobot(body);
    if (S.tab === 'scen') return paintScen(body);
    if (S.tab === 'test') return paintTest(body);
    if (S.tab === 'train') return paintTrain(body);
    return paintSettings(body);
  }

  // Robot ─────────────────────────────────────────────────────────────────────────────────────────────────────────
  function paintRobot(body) {
    var pr = S.profile;
    var subs = [['overview', 'Overview'], ['sensors', 'Sensors & actuators'], ['json', 'JSON']];
    var h = '<div class="rl-page"><div class="rl-sub">' + subs.map(function (x) { return '<button data-sub="' + x[0] + '" class="' + (S.robotSub === x[0] ? 'on' : '') + '">' + x[1] + '</button>'; }).join('') + '</div>';
    if (!pr) {
      h += '<div class="rl-note warn">This project has no robot profile yet (' + esc(folder) + '/robots/&lt;robot&gt;/&lt;robot&gt;.profile.json). Import a robot below and its profile is made from the model; or ask the agent to write one.</div>' + importBox() + '</div>';
      body.innerHTML = h; wireImport(body); wireSubs(body); return;
    }
    if (S.outside.__profile) h += '<div class="rl-note">The profile or a motor was changed outside the dashboard (by hand or by the agent) and has been read again.</div>';
    if (S.robotSub === 'overview') h += '<div class="rl-split"><div class="rl-card rl-ov"></div><div class="rl-3d"></div></div>';
    else if (S.robotSub === 'sensors') h += '<div class="rl-split" style="grid-template-columns:minmax(640px,1.7fr) minmax(340px,1fr)"><div class="rl-card rl-diag"></div><div style="display:grid;grid-template-rows:1fr auto;gap:10px;min-height:0"><div class="rl-3d"></div><div class="rl-card rl-sprops" style="max-height:' + (S.act ? 520 : 300) + 'px;overflow:auto"></div></div></div>';
    else h += '<div class="rl-ed"><div class="rl-ed-wrap"></div><div class="rl-ed-msg viz-muted"></div></div>';
    body.innerHTML = h + '</div>';
    wireSubs(body);
    var v3 = body.querySelector('.rl-3d');
    if (v3) { V.attach(v3); paintSensorsInView(); }
    if (S.robotSub === 'overview') paintOverview(body.querySelector('.rl-ov'));
    if (S.robotSub === 'sensors') { paintDiagram(body.querySelector('.rl-diag')); if (S.act) paintActuatorProps(body.querySelector('.rl-sprops')); else paintSensorProps(body.querySelector('.rl-sprops')); }
    if (S.robotSub === 'json') jsonEditor(body.querySelector('.rl-ed-wrap'), JSON.stringify(pr, null, 1), function (v) { S.profile = v; changed(); }, body.querySelector('.rl-ed-msg'));
  }
  function wireSubs(body) { body.querySelectorAll('[data-sub]').forEach(function (b) { b.onclick = function () { S.robotSub = b.getAttribute('data-sub'); remember(); paintBody(); }; }); }
  function jointsOf(pattern) {
    var all = ((S.status && S.status.robot && S.status.robot.joints) || []), re;
    try { re = new RegExp('^(?:' + pattern + ')$'); } catch (e) { return null; }
    return all.filter(function (j) { return re.test(j); });
  }
  function paintOverview(el) {
    var pr = S.profile, r = (S.status && S.status.robot) || {}, imp = S.imp || {};
    var groups = pr.joint_groups || {}, acts = pr.actuators || [];
    var h = '<h4 class="rl-h">' + esc(pr.name || 'Robot') + '</h4><div class="rl-kv">' +
      '<span>Model</span><span>' + esc(pr.model) + '</span>' +
      '<span>From</span><span class="viz-small">' + esc((pr.source && pr.source.from) || imp.origin || '—') + '</span>' +
      '<span>Licence</span><span>' + esc((pr.source && pr.source.license) || '—') + '</span>' +
      '<span>Mass</span><span>' + (r.mass_kg != null ? esc(r.mass_kg) + ' kg' : '—') + '</span>' +
      '<span>Driven joints</span><span>' + (r.joints ? r.joints.length : '—') + '</span></div>' +
      '<h4 class="rl-h">Body</h4><div class="rl-form">' +
      field('Base', txt('base', 180)) + field('Feet', '<input class="viz-in" data-p="body.feet" data-list="1" style="width:260px">', 'bodies, comma separated') +
      field('Torso', txt('body.torso', 180), 'touching the ground here is a fall') +
      field('Standing height', '<input class="viz-in rl-num" data-p="body.standing_height">', 'm, or auto') +
      field('Fallen below', num('body.fall_height', 0.01) + ' m', 'base height above the ground') +
      field('Step height', num('body.step_height', 0.01) + ' m', 'how high a swinging foot should rise') +
      field('Control', num('control.rate_hz', 1) + ' Hz · action scale ' + num('control.action_scale', 0.05)) + '</div>' +
      '<h4 class="rl-h">Joint groups and motors</h4><div style="padding:0 12px 12px"><table class="rl-tbl"><tr><th>group</th><th>joints (pattern)</th><th>matches</th><th>default</th><th>kp</th><th>kv</th><th>effort</th></tr>' +
      Object.keys(groups).map(function (g) {
        var ai = acts.findIndex(function (a) { return a.group === g; }), m = jointsOf(groups[g]);
        var dflt = pr.default_pose && pr.default_pose[g] != null ? num('default_pose.' + g, 0.01, 62) : '<span class="viz-muted viz-small">per joint</span>';
        return '<tr><td>' + esc(g) + '</td><td><input class="viz-in" data-p="joint_groups.' + g + '" style="width:200px;font-family:var(--mono,monospace);font-size:12px"></td>' +
          '<td>' + (m == null ? '<span class="rl-b bad">bad pattern</span>' : m.length ? '<span class="rl-b good" title="' + esc(m.join(', ')) + '">' + m.length + '</span>' : (r.joints ? '<span class="rl-b warn">none</span>' : '<span class="viz-muted">?</span>')) + '</td>' +
          '<td>' + dflt + '</td>' +
          (ai >= 0 ? '<td>' + num('actuators.' + ai + '.kp', 1, 58) + '</td><td>' + num('actuators.' + ai + '.kv', 0.5, 50) + '</td><td>' + num('actuators.' + ai + '.effort', 1, 58) + '</td>' : '<td colspan="3" class="viz-muted viz-small">no motor rule</td>') + '</tr>';
      }).join('') + '</table>' +
      '<div class="viz-small viz-muted" style="padding-top:6px">Every scenario uses these: the feet, the groups and the motors are named here once, so a scenario never names a joint.</div></div>' +
      '<h4 class="rl-h">Replace the robot</h4>' + importBox();
    el.innerHTML = h;
    bind(el, pr, function () { changed(); });
    el.querySelectorAll('[data-p^="joint_groups."]').forEach(function (inp) { inp.addEventListener('change', function () { paintBody(); }); });
    wireImport(el);
  }
  function importBox() {
    return '<div style="padding:0 12px 12px;display:grid;grid-template-columns:1fr 160px auto;gap:6px">' +
      '<input class="viz-in rl-src" placeholder="Robots/Unitree/H1/h1.usd">' + '<input class="viz-in rl-name" placeholder="name">' +
      '<button class="viz-btn rl-import">Import from NVIDIA\'s catalog</button>' +
      '<span class="viz-small viz-muted" style="grid-column:1/-1">A path of Isaac Sim\'s catalog, a URL, or a USD file or zip in the project\'s assets. The import makes the robot\'s model and a first profile for you to check here.</span></div>';
  }
  function wireImport(el) {
    var b = el.querySelector('.rl-import'); if (!b) return;
    b.onclick = function () {
      var src = el.querySelector('.rl-src').value.trim(), name = el.querySelector('.rl-name').value.trim();
      if (!src) { say('Name the robot to import first.'); return; }
      start({ action: 'Import', source: src, name: name }, 'Importing ' + src);
    };
  }

  // the sensor diagram: sensors on the left, what the policy and the critic read on the right
  // the diagram: sensors on the left feed the policy (and the critic); the policy's joint targets go to the motors on the right
  var MOTOR_COLS = ['#f59e0b', '#a78bfa', '#34d399', '#f472b6', '#60a5fa', '#fb7185', '#2dd4bf', '#facc15'];
  function motorColor(id) { var ids = Object.keys(S.motors).sort(), k = ids.indexOf(id); return k < 0 ? '#8a93a3' : MOTOR_COLS[k % MOTOR_COLS.length]; }
  function groupLabel(g) { return String(g || '').replace(/_/g, ' ').replace(/^./, function (c) { return c.toUpperCase(); }); }
  function jointsOf(g) {
    var rx = ((S.profile || {}).joint_groups || {})[g], card = Object.keys(S.cards).map(function (n) { return S.cards[n]; })[0], js = card && card.control && card.control.joints;
    if (!rx || !js) return null;
    try { var re = new RegExp('^(?:' + rx + ')$'); return js.filter(function (j) { return re.test(j) || re.test(j + '_joint'); }); } catch (e) { return null; }
  }
  function envelope(m) {
    var t = m.torque || {}, sp = m.speed || {}, pk = +t.peak_nm || 0, w0 = +sp.no_load_rad_s || 0, wk = sp.full_torque_rad_s != null ? +sp.full_torque_rad_s : w0 / 2;
    if (Array.isArray(m.curve) && m.curve.length > 1) {
      var pts = m.curve.map(function (p) { return [+p[0], +p[1]]; }).sort(function (a, b) { return a[0] - b[0]; });
      wk = Math.max.apply(null, pts.filter(function (p) { return p[1] >= 0.98 * pk; }).map(function (p) { return p[0]; }).concat([0]));
      var z = pts.filter(function (p) { return p[1] <= 0.02 * pk && p[0] > wk; });
      w0 = z.length ? z[0][0] : pts[pts.length - 1][0];
    }
    return { peak: pk, cont: +t.continuous_nm || null, wk: wk, w0: w0 };
  }
  function paintDiagram(el) {
    var pr = S.profile, sens = (pr.sensors || []).concat(SOURCES_EXTRA), obs = pr.observations || {};
    var pol = obs.policy || [], cri = obs.critic || [], acts = pr.actuators || [];
    var W = 1000, bw = 236, px = 330, pw = 270, ax = 732, aw = 256, y = 16, rowH = 20, outs = {};
    var svg = '', wires = '';
    sens.forEach(function (s) {
      var T = SENSOR_TYPES[s.type] || { label: s.type, icon: '•', color: 0x888888 };
      var hgt = 38 + (s.outputs || []).length * rowH, on = s.id === S.sensor && !S.act, col = '#' + ('00000' + T.color.toString(16)).slice(-6);
      svg += '<g class="blk" data-s="' + esc(s.id) + '"><rect class="box" x="12" y="' + y + '" width="' + bw + '" height="' + hgt + '" rx="8" fill="var(--panel-2)" stroke="' + (on ? 'var(--accent)' : 'var(--line)') + '" stroke-width="' + (on ? 2 : 1) + '"/>' +
        '<rect x="12" y="' + y + '" width="5" height="' + hgt + '" rx="2" fill="' + col + '"/>' +
        '<text x="26" y="' + (y + 18) + '" font-size="12.5" font-weight="600" fill="var(--ink)">' + esc(T.icon + '  ' + (s.name || T.label)) + '</text>' +
        '<text x="26" y="' + (y + 32) + '" font-size="11" fill="var(--ink-3)">' + esc([s.mount ? 'on ' + s.mount.link : (s.type === 'command' ? 'what the robot is asked' : s.type === 'policy' ? 'feedback' : s.type === 'privileged' ? 'exact, simulator only' : ''), s.rate_hz ? s.rate_hz + ' Hz' : '', s.latency_ms ? s.latency_ms + ' ms' : ''].filter(Boolean).join(' · ')) + '</text>';
      (s.outputs || []).forEach(function (o, k) {
        var yy = y + 38 + k * rowH + 10;
        svg += '<text x="' + (12 + bw - 14) + '" y="' + (yy + 4) + '" font-size="11.5" text-anchor="end" fill="var(--ink-2)">' + esc(o) + '</text><circle cx="' + (12 + bw) + '" cy="' + yy + '" r="4" fill="' + col + '"/>';
        outs[s.id + '/' + o] = { x: 12 + bw, y: yy, col: col, priv: s.type === 'privileged' };
      });
      svg += '</g>';
      y += hgt + 12;
    });
    var leftH = y;
    // the policy: what it reads on its left, the joint targets it writes on its right
    function reads(list, y0, who) {
      var out = '';
      list.forEach(function (o, k) {
        var yy = y0 + k * rowH + 8, src = outs[(o.from || '') + '/' + o.term], warn = who === 'policy' && src && src.priv;
        out += '<circle cx="' + px + '" cy="' + yy + '" r="4" fill="' + (src ? src.col : 'var(--bad)') + '"/>' +
          '<text x="' + (px + 12) + '" y="' + (yy + 4) + '" font-size="11.5" fill="' + (warn ? 'var(--warn)' : src ? 'var(--ink-2)' : 'var(--bad)') + '">' + esc(o.term + (o.scale ? ' ×' + o.scale : '')) + (warn ? ' ⚠' : '') + (src ? '' : ' (no source)') + '</text>';
        if (src) {
          var x1 = src.x + 4, x2 = px - 4, mx = (x1 + x2) / 2;
          wires += '<path d="M' + x1 + ',' + src.y + ' C' + mx + ',' + src.y + ' ' + mx + ',' + yy + ' ' + x2 + ',' + yy + '" fill="none" stroke="' + (warn ? 'var(--warn)' : src.col) + '" stroke-width="1.6" opacity=".8"' + (warn || who === 'critic' ? ' stroke-dasharray="5 4"' : '') + '/>';
        }
      });
      return out;
    }
    var rows = Math.max(pol.length, acts.length), p0 = 16, ph = 30 + rows * rowH + 8;
    var g = '<rect x="' + px + '" y="' + p0 + '" width="' + pw + '" height="' + ph + '" rx="8" fill="var(--panel)" stroke="var(--line)"/>' +
      '<text x="' + (px + 12) + '" y="' + (p0 + 19) + '" font-size="12.5" font-weight="600" fill="var(--ink)">Policy reads</text>' +
      '<text x="' + (px + pw - 12) + '" y="' + (p0 + 19) + '" font-size="12.5" font-weight="600" text-anchor="end" fill="var(--ink)">writes</text>' +
      '<line x1="' + (px + pw * 0.58) + '" y1="' + (p0 + 28) + '" x2="' + (px + pw * 0.58) + '" y2="' + (p0 + ph - 8) + '" stroke="var(--line)"/>' +
      reads(pol, p0 + 30, 'policy');
    var tgt = {};
    acts.forEach(function (a, k) {
      var yy = p0 + 30 + k * rowH + 8, js = jointsOf(a.group), col = motorColor(a.motor);
      g += '<text x="' + (px + pw - 12) + '" y="' + (yy + 4) + '" font-size="11.5" text-anchor="end" fill="var(--ink-2)">' + esc((a.group || a.joints) + (js ? ' ×' + js.length : '')) + '</text><circle cx="' + (px + pw) + '" cy="' + yy + '" r="4" fill="' + col + '"/>';
      tgt[k] = { x: px + pw, y: yy, col: col };
    });
    var c0 = p0 + ph + 14, ch = 30 + cri.length * rowH + 6;
    g += '<rect x="' + px + '" y="' + c0 + '" width="' + pw + '" height="' + ch + '" rx="8" fill="var(--panel)" stroke="var(--line)"/>' +
      '<text x="' + (px + 12) + '" y="' + (c0 + 19) + '" font-size="12.5" font-weight="600" fill="var(--ink)">Critic also reads (training only)</text>' + reads(cri, c0 + 30, 'critic');
    var midH = c0 + ch + 16;
    // the motors: one block per joint group, its motor and its controller
    var ay = 16, ab = '';
    // (a line longer than the block is cut short with …, the whole of it in its tooltip)
    var fitT = function (s, fs) { s = String(s); var n = Math.floor((aw - 26) / (fs * 0.56)); return s.length > n ? s.slice(0, Math.max(1, n - 1)) + '…' : s; };
    acts.forEach(function (a, k) {
      var m = S.motors[a.motor], e = m ? envelope(m) : null, on = S.act === (a.group || a.joints), col = motorColor(a.motor), hgt = 76;
      var js = jointsOf(a.group), ry = ay + 22;
      ab += '<g class="ablk" data-a="' + esc(a.group || a.joints) + '"><rect x="' + ax + '" y="' + ay + '" width="' + aw + '" height="' + hgt + '" rx="8" fill="var(--panel-2)" stroke="' + (on ? 'var(--accent)' : 'var(--line)') + '" stroke-width="' + (on ? 2 : 1) + '"/>' +
        '<rect x="' + (ax + aw - 5) + '" y="' + ay + '" width="5" height="' + hgt + '" rx="2" fill="' + col + '"/>' +
        '<circle cx="' + ax + '" cy="' + ry + '" r="4" fill="' + col + '"/>' +
        '<text x="' + (ax + 12) + '" y="' + (ay + 18) + '" font-size="12.5" font-weight="600" fill="var(--ink)">⚙ ' + esc(groupLabel(a.group || 'joints')) + (js ? '<tspan fill="var(--ink-3)" font-weight="400"> · ' + js.length + ' joint' + (js.length === 1 ? '' : 's') + '</tspan>' : '') + '</text>' +
        '<text x="' + (ax + 12) + '" y="' + (ay + 34) + '" font-size="11.5" fill="' + (m ? 'var(--ink-2)' : a.motor ? 'var(--bad)' : 'var(--ink-3)') + '">' + (function (s) { return '<title>' + esc(s) + '</title>' + esc(fitT(s, 11.5)); })(m ? m.name || a.motor : a.motor ? a.motor + ' (no such motor)' : 'ideal position servo') + '</text>' +
        '<text x="' + (ax + 12) + '" y="' + (ay + 50) + '" font-size="11" fill="var(--ink-3)">' + (function (s) { return '<title>' + esc(s) + '</title>' + esc(fitT(s, 11)); })(e ? e.peak + ' N·m · full torque to ' + e.wk + ' rad/s, none at ' + e.w0 : (a.effort ? a.effort + ' N·m' : 'no torque or speed limit')) + '</text>' +
        '<text x="' + (ax + 12) + '" y="' + (ay + 66) + '" font-size="11" fill="var(--ink-3)">' + esc(fitT('kp ' + a.kp + ' · kv ' + a.kv + (m && m.delay_ms ? ' · ' + m.delay_ms + ' ms' : '') + (m && (m.source || {}).kind === 'assigned' ? ' · assigned values' : ''), 11)) + '</text></g>';
      var t = tgt[k];
      if (t) { var x1 = t.x + 4, x2 = ax - 4, mx = (x1 + x2) / 2; wires += '<path d="M' + x1 + ',' + t.y + ' C' + mx + ',' + t.y + ' ' + mx + ',' + ry + ' ' + x2 + ',' + ry + '" fill="none" stroke="' + col + '" stroke-width="1.6" opacity=".8"/>'; }
      ay += hgt + 10;
    });
    var H = Math.max(leftH, midH, ay + 6);
    var privInPolicy = pol.filter(function (o) { var s2 = outs[(o.from || '') + '/' + o.term]; return s2 && s2.priv; });
    var note = privInPolicy.length ? '<div class="rl-note warn"><b>The policy reads simulator truth:</b> ' + esc(privInPolicy.map(function (o) { return o.term; }).join(', ')) +
      '. A real ' + esc(pr.name || 'robot') + ' cannot know this exactly, so a policy trained on it may fail on hardware. Feed it from a sensor instead (the lidar\'s or the depth camera\'s height map), or move it to the critic.</div>' : '';
    var ideal = acts.filter(function (a) { return !a.motor; }).map(function (a) { return a.group; });
    if (ideal.length) note += '<div class="rl-note">' + esc(ideal.join(', ')) + (ideal.length > 1 ? ' have' : ' has') + ' no motor model: ideal position servos (instant, any torque at any speed). Pick a motor for them.</div>';
    el.innerHTML = '<h4 class="rl-h">Sensors → policy → actuators</h4>' + note + '<div style="padding:0 0 10px;overflow-x:auto"><svg width="100%" style="min-width:' + W + 'px" viewBox="0 0 ' + W + ' ' + H + '" height="' + H + '">' + wires + svg + g + ab + '</svg></div>';
    el.querySelectorAll('.blk').forEach(function (b) { b.onclick = function () { var id = b.getAttribute('data-s'); if (!(S.profile.sensors || []).some(function (x) { return x.id === id; })) return; S.sensor = id; S.act = null; remember(); paintBody(); }; });
    el.querySelectorAll('.ablk').forEach(function (b) { b.style.cursor = 'pointer'; b.onclick = function () { S.act = b.getAttribute('data-a'); remember(); paintBody(); }; });
  }
  // what the motors of a group did: live while training, else from the newest policy card that has it
  function motorStats(g) {
    var rows = trainRows(), r = null;
    for (var i = rows.length - 1; i >= 0; i--) if (rows[i].motors && rows[i].motors.groups && rows[i].motors.groups[g]) { r = rows[i]; break; }
    if (r && ctx.run.active) return { where: 'now, training ' + r.scenario, m: r.motors.groups[g] };
    var best = null;
    Object.keys(S.cards).forEach(function (n) { var c = S.cards[n], mm = c && c.scores && c.scores.motors; if (mm && mm.groups && mm.groups[g] && (!best || String(c.made) > String(best.c.made))) best = { c: c, n: n }; });
    return best ? { where: 'end of training ' + best.n, m: best.c.scores.motors.groups[g] } : r ? { where: 'training ' + r.scenario, m: r.motors.groups[g] } : null;
  }
  function torqueChart(m, st) {
    var e = envelope(m), W = 300, H = 120, L = 34, B = 18, xmax = Math.max(e.w0 * 1.1, st ? st.peak_speed_rad_s * 1.1 : 0, 1), ymax = e.peak * 1.15 || 1;
    var X = function (w) { return L + (W - L - 8) * w / xmax; }, Y = function (t) { return H - B - (H - B - 8) * t / ymax; };
    var line = 'M' + X(0) + ',' + Y(e.peak) + ' L' + X(e.wk) + ',' + Y(e.peak) + ' L' + X(e.w0) + ',' + Y(0);
    var h = '<svg width="100%" viewBox="0 0 ' + W + ' ' + H + '" style="max-width:420px;display:block">' +
      '<line x1="' + L + '" y1="' + Y(0) + '" x2="' + (W - 6) + '" y2="' + Y(0) + '" stroke="var(--line)"/><line x1="' + L + '" y1="8" x2="' + L + '" y2="' + Y(0) + '" stroke="var(--line)"/>' +
      '<path d="' + line + ' L' + X(0) + ',' + Y(0) + ' Z" fill="color-mix(in srgb,' + motorColor(m.id) + ' 14%,transparent)"/><path d="' + line + '" fill="none" stroke="' + motorColor(m.id) + '" stroke-width="2"/>' +
      (e.cont ? '<line x1="' + L + '" y1="' + Y(e.cont) + '" x2="' + X(e.wk + (e.w0 - e.wk) * (1 - e.cont / e.peak)) + '" y2="' + Y(e.cont) + '" stroke="var(--ink-3)" stroke-dasharray="4 3"/><text x="' + (L + 4) + '" y="' + (Y(e.cont) - 3) + '" font-size="9.5" fill="var(--ink-3)">continuous ' + e.cont + '</text>' : '') +
      '<text x="' + (L - 4) + '" y="' + (Y(e.peak) + 3) + '" font-size="9.5" text-anchor="end" fill="var(--ink-3)">' + e.peak + '</text>' +
      '<text x="' + (L - 4) + '" y="' + (Y(0) + 3) + '" font-size="9.5" text-anchor="end" fill="var(--ink-3)">0</text>' +
      '<text x="' + X(e.wk) + '" y="' + (H - 4) + '" font-size="9.5" text-anchor="middle" fill="var(--ink-3)">' + e.wk + '</text><text x="' + X(e.w0) + '" y="' + (H - 4) + '" font-size="9.5" text-anchor="middle" fill="var(--ink-3)">' + e.w0 + ' rad/s</text>' +
      '<text x="' + (L + 4) + '" y="16" font-size="9.5" fill="var(--ink-3)">N·m</text>';
    if (st) h += '<circle cx="' + X(st.peak_speed_rad_s) + '" cy="' + Y(st.peak_torque_nm) + '" r="4" fill="var(--run)"/><text x="' + (X(st.peak_speed_rad_s) + 6) + '" y="' + (Y(st.peak_torque_nm) - 4) + '" font-size="9.5" fill="var(--run)">peaks used</text>';
    return h + '</svg>';
  }
  function paintActuatorProps(el) {
    var pr = S.profile, acts = pr.actuators || [], i = acts.findIndex(function (a) { return (a.group || a.joints) === S.act; });
    if (i < 0) { el.innerHTML = '<div class="viz-pad viz-muted">Pick a motor in the diagram.</div>'; return; }
    var a = acts[i], m = S.motors[a.motor], ids = Object.keys(S.motors).sort(), b = 'actuators.' + i + '.';
    var users = acts.filter(function (x) { return x.motor && x.motor === a.motor; }).map(function (x) { return x.group; });
    var h = '<h4 class="rl-h">⚙ ' + esc(groupLabel(a.group)) + ' <span class="viz-muted" style="text-transform:none;letter-spacing:0">· its motor and controller</span></h4><div class="rl-form">' +
      field('Motor', '<select class="viz-in rl-msel"><option value="">ideal position servo</option>' + ids.map(function (id) { return '<option value="' + esc(id) + '"' + (id === a.motor ? ' selected' : '') + '>' + esc(S.motors[id].name || id) + '</option>'; }).join('') + '</select>', 'swap it here') +
      field('Stiffness kp', num(b + 'kp', 1) + ' N·m/rad') + field('Damping kv', num(b + 'kv', 0.5) + ' N·m·s/rad') + '</div>';
    if (m) {
      var st = motorStats(a.group), mb = 'M.';
      h += '<h4 class="rl-h">' + esc(m.name || a.motor) + (users.length > 1 ? ' <span class="viz-muted" style="text-transform:none;letter-spacing:0">· also drives ' + esc(users.filter(function (u) { return u !== a.group; }).join(', ')) + '</span>' : '') + '</h4>' +
        '<div style="padding:0 12px" class="rl-tchart">' + torqueChart(m, st && st.m) + '</div>' +
        (st ? '<div class="viz-small viz-muted" style="padding:4px 12px 0">' + esc(st.where) + ': peak ' + st.m.peak_torque_nm + ' N·m (' + st.m.peak_torque_pct + '% of peak) at up to ' + st.m.peak_speed_rad_s + ' rad/s · at its limit ' + st.m.at_limit_pct + '% of the time · above continuous ' + st.m.above_continuous_pct + '% · ' + st.m.power_w + ' W</div>' : '') +
        '<div class="rl-form rl-mform">' +
        field('Peak torque', num(mb + 'torque.peak_nm', 1) + ' N·m') + field('Continuous torque', num(mb + 'torque.continuous_nm', 1) + ' N·m') +
        field('Full torque up to', num(mb + 'speed.full_torque_rad_s', 0.5) + ' rad/s') + field('No torque left at', num(mb + 'speed.no_load_rad_s', 0.5) + ' rad/s') +
        field('Rotor inertia', num(mb + 'rotor_inertia_kgm2', 0.005) + ' kg·m²', 'as seen at the joint') + field('Friction', num(mb + 'friction_nm', 0.1) + ' N·m') +
        field('Damping', num(mb + 'damping_nms', 0.1) + ' N·m·s/rad') + field('Command delay', num(mb + 'delay_ms', 1) + ' ms') +
        field('Varies by', num(mb + 'variation.strength_pct', 1, 60) + ' % torque · ' + num(mb + 'variation.kp_pct', 1, 60) + ' % kp · ' + num(mb + 'variation.kd_pct', 1, 60) + ' % kv', 'from robot to robot, in training') +
        field('Extra delay', pair(mb + 'variation.delay_ms', 1) + ' ms', 'in training') +
        '<div class="full viz-small viz-muted">' + esc(((m.source || {}).kind === 'assigned' ? 'Assigned values. ' : (m.source || {}).kind === 'datasheet' ? 'From the datasheet. ' : '') + ((m.source || {}).note || '')) + (m.curve ? ' The torque–speed limit comes from the datasheet curve (' + m.curve.length + ' points).' : '') + '</div>' +
        '<div class="full viz-small viz-muted">In training the joints are driven by torque: kp and kv make it, the motor limits it by speed, and it arrives after the command delay. Each robot\'s motors differ within the variation.</div></div>';
    } else if (a.motor) h += '<div class="rl-note bad" style="margin:0 12px 12px">No motor called ' + esc(a.motor) + ' in ' + esc(folder) + '/actuators/.</div>';
    else h += '<div class="viz-pad viz-small viz-muted">An ideal position servo: it reaches any target at once with any torque. Pick a motor to train with real limits.</div>';
    el.innerHTML = h;
    bind(el.querySelector('.rl-form'), pr, function () { changed(); paintDiagramOnly(); });
    var mf = el.querySelector('.rl-mform');
    if (mf && m) bind(mf, { M: m }, function () { changed(); paintDiagramOnly(); var c = el.querySelector('.rl-tchart'); if (c) c.innerHTML = torqueChart(m, (motorStats(a.group) || {}).m); });
    el.querySelector('.rl-msel').onchange = function () { var v = this.value; if (v) a.motor = v; else delete a.motor; changed(); paintBody(); };
  }
  function paintDiagramOnly() { var d = ctx.el.querySelector('.rl-diag'); if (d) paintDiagram(d); }
  function paintSensorProps(el) {
    var pr = S.profile, i = (pr.sensors || []).findIndex(function (s) { return s.id === S.sensor; });
    if (i < 0) { el.innerHTML = '<div class="viz-pad viz-muted">Pick a sensor in the diagram.</div>'; return; }
    var s = pr.sensors[i], T = SENSOR_TYPES[s.type] || { label: s.type }, b = 'sensors.' + i + '.';
    var h = '<h4 class="rl-h">' + esc(s.name || T.label) + ' <span class="viz-muted" style="text-transform:none;letter-spacing:0">· ' + esc(T.label) + '</span></h4><div class="rl-form">';
    if (s.mount) h += field('Mounted on', txt(b + 'mount.link', 200));
    if (s.rate_hz != null) h += field('Rate', num(b + 'rate_hz', 1) + ' Hz');
    if (s.latency_ms != null) h += field('Latency', num(b + 'latency_ms', 1) + ' ms');
    if (s.fov_deg) h += field('Field of view', num(b + 'fov_deg.0', 1) + ' × ' + num(b + 'fov_deg.1', 1) + ' °');
    if (s.elevation_deg) h += field('Elevation', pair(b + 'elevation_deg', 1) + ' °');
    if (s.range_m) h += field('Range', pair(b + 'range_m', 0.1) + ' m');
    if (s.resolution) h += field('Resolution', num(b + 'resolution.0', 1) + ' × ' + num(b + 'resolution.1', 1) + ' px');
    Object.keys(s.noise || {}).forEach(function (k) { h += field('Noise · ' + k.replace(/_/g, ' '), num(b + 'noise.' + k, 0.01)); });
    h += field('Feeds', '<span class="viz-small">' + esc((s.outputs || []).join(', ')) + '</span>');
    if (s.note) h += '<div class="full viz-small viz-muted">' + esc(s.note) + '</div>';
    if (s.type === 'depth_camera' || s.type === 'lidar') h += '<div class="full viz-small viz-muted">Its outputs are not simulated yet: until they are, the height map the policy reads comes from simulator truth.</div>';
    else if (s.type !== 'privileged') h += '<div class="full viz-small viz-muted">Its noise, latency and rate apply in training to what it feeds the policy.</div>';
    el.innerHTML = h + '</div>';
    bind(el, pr, function () { changed(); paintSensorsInView(); });
  }

  // Scenarios ─────────────────────────────────────────────────────────────────────────────────────────────────────
  // a policy trained with other motors (or gains) than the profile names now: it needs training again (fine-tuning)
  function motorsChanged(n) {
    var c = S.cards[n], pr = S.profile;
    if (!c || !pr) return false;
    var now = (pr.actuators || []).filter(function (a) { return a.motor; }).map(function (a) { var m = S.motors[a.motor] || {}; return [a.group, a.motor, +a.kp, +a.kv, +((m.torque || {}).peak_nm || 0)].join('|'); }).sort();
    var then = (c.actuators || []).map(function (a) { return [a.group, a.motor, +a.kp, +a.kv, +(a.peak_nm || 0)].join('|'); }).sort();
    return now.join(',') !== then.join(',');
  }
  function scenCard(n, i, opts) {
    var t = S.tasks[n] || {}, c = S.cards[n], st = statusOf(n), L = liveFor(n), badge, q;
    if (dirty(n)) badge = '<span class="rl-b warn">not saved</span>';
    else if (st && !st.ok) badge = '<span class="rl-b bad">problem</span>';
    else if (L) badge = '<span class="rl-b run">' + spin() + 'training</span>';
    else if ((q = queuedAt(n))) badge = '<span class="rl-b wait">' + (q[0] === 1 ? 'next' : 'queued · ' + q[0] + ([0, 'st', 'nd', 'rd'][q[0]] || 'th') + ' in line') + '</span>';
    else if (c && c.scores) badge = '<span class="rl-b good">trained · ' + Math.round(c.scores.score || 0) + '%</span>';
    else badge = '<span class="rl-b">not trained</span>';
    var kinds = get(t, 'scene.terrain.kinds');
    var meta = (kinds ? Object.keys(kinds).filter(function (k) { return kinds[k] > 0; }).map(function (k) { return KIND_LABEL[k] || k; }).join(', ') : 'flat ground') + ' · ' + ((t.training || {}).minutes || '?') + ' min';
    var stc = L ? ' live rl-st-run' : (c && c.scores && !queuedAt(n)) ? ' rl-st-done' : ' rl-st-todo';
    var h = '<div class="rl-sc' + (opts && opts.on ? ' on' : '') + stc + '" data-n="' + esc(n) + '"><div class="rl-row">' + badge + (L ? '<span class="viz-small viz-muted">' + Math.floor(L.done) + ' / ' + L.total + ' min</span>' : '') + (S.outside[n] ? '<span class="viz-small viz-muted" title="changed outside the dashboard">edited outside</span>' : '') +
      (!L && c && c.scores && motorsChanged(n) ? '<span class="rl-b warn" title="Its policy was trained with other motors or gains than the robot has now: train it again (continuing from it) to adapt.">motors changed</span>' : '') + '</div>' +
      '<div class="t">' + (i + 1) + ' · ' + esc(n) + '</div>';
    if (L) h += '<div class="rl-bar"><i style="width:' + L.pct.toFixed(1) + '%"></i></div><div class="rl-st">' + L.stats.map(function (x) { return '<span>' + esc(x[0]) + ' <b>' + esc(x[1]) + '</b></span>'; }).join('') + '</div>' + (L.trend ? '<div class="m" style="margin-top:3px">' + esc(L.trend) + '</div>' : '');
    else h += '<div class="m">' + esc(t.description ? t.description.replace(/^Scenario \d+ · [^:]+: /, '') : meta) + '</div><div class="m" style="margin-top:3px">' + esc(meta) + '</div>';
    if (st && !st.ok) h += '<div class="m" style="color:var(--bad)">' + esc(String(st.problem || '').slice(0, 160)) + '</div>';
    return h + '</div>';
  }
  function statusOf(n) { return ((S.status && S.status.scenarios) || []).filter(function (s) { return s.name === n; })[0]; }
  function paintScen(body) {
    var h = '<div class="rl-stack">' + S.order.map(function (n, i) { return scenCard(n, i, { on: n === S.sel }); }).join('') +
      '<div class="rl-stleg"><span><i class="r"></i>training</span><span><i class="d"></i>trained</span><span><i class="t"></i>to train</span></div>' +
      '<div class="viz-small viz-muted" style="padding:4px 2px">The scenarios train in this order, each continuing from the one before. New scenarios: ask the agent, or copy one in JSON.</div></div>' +
      '<div class="rl-page rl-scenpage"></div>';
    body.innerHTML = h;
    body.querySelectorAll('.rl-stack [data-n]').forEach(function (d) { d.onclick = function () { S.sel = d.getAttribute('data-n'); remember(); paintBody(); }; });
    paintScenPage(body.querySelector('.rl-scenpage'));
  }
  function timeOut(t) { return (t.terminations || []).filter(function (z) { return z.term === 'time_out'; })[0]; }
  function event(t, when, term) { return ((t.events || {})[when] || []).filter(function (z) { return z.term === term; })[0]; }
  function paintScenPage(el) {
    var t = S.tasks[S.sel];
    if (!t) { el.innerHTML = '<div class="viz-pad viz-muted">No scenario yet: the scenarios are the task files in ' + esc(folder) + '/tasks/.</div>'; return; }
    var subs = [['goal', 'Goal'], ['commands', 'Commands'], ['world', 'World'], ['rewards', 'Rewards'], ['events', 'Pushes and starts'], ['training', 'Training'], ['json', 'JSON']];
    var h = '<div class="rl-sub">' + subs.map(function (x) { return '<button data-ss="' + x[0] + '" class="' + (S.scenSub === x[0] ? 'on' : '') + '">' + x[1] + '</button>'; }).join('') + '</div><div class="rl-pane">';
    var sub = S.scenSub, stn = statusOf(S.sel);
    if (stn && !stn.ok) h += '<div class="rl-note bad"><b>Check found a problem:</b> ' + esc(stn.problem || '') + '</div>';
    else if (stn && stn.notes && stn.notes.length) h += '<div class="rl-note warn">' + stn.notes.map(esc).join('<br>') + '</div>';
    if (sub === 'goal') {
      h += '<h4 class="rl-h">' + esc(S.sel) + '</h4><div class="rl-form"><div class="full"><textarea class="viz-in" data-p="description" rows="3" style="width:100%;box-sizing:border-box"></textarea></div>' +
        field('Attempt length', '<input type="number" class="viz-in rl-num rl-tout" step="1"> s') +
        field('Succeeds when', '<label><input type="checkbox" data-p="success.survive" data-bool="1"> the robot is still up when the attempt ends</label>') +
        (t.commands ? '<div class="full viz-small viz-muted">Walking scenarios also count how well the commanded speed is kept: the score is the share still up × the share of the speed kept.</div>' : '') +
        field('Fails when', '<span class="viz-small">' + esc((t.terminations || []).filter(function (z) { return z.term !== 'time_out'; }).map(function (z) { return z.name || z.term; }).join(', ') || '—') + '</span>', 'the conditions in JSON') + '</div>';
    } else if (sub === 'commands') {
      if (!t.commands) h += '<div class="rl-note">This scenario gives no commands: the robot is asked to stand. Add them to make it walk.</div><div style="padding:0 12px"><button class="viz-btn rl-addcmd">Add walking commands</button></div>';
      else h += '<div class="rl-form"><div class="full viz-small viz-muted">What the robot is asked to do: drawn at random for each robot, again every few seconds.</div>' +
        field('Forward speed', pair('commands.lin_x', 0.1) + ' m/s') + field('Sideways speed', pair('commands.lin_y', 0.1) + ' m/s') +
        field('Turning', pair('commands.ang_z', 0.1) + ' rad/s') + field('Standing still', num('commands.still_share', 0.05) + ' share of the robots') +
        field('New command every', pair('commands.resample_s', 1) + ' s') + '</div>';
    } else if (sub === 'world') {
      var tr = get(t, 'scene.terrain');
      h += '<h4 class="rl-h">Ground</h4><div class="rl-form">' + field('Ground', '<label><input type="radio" name="g" value="flat"' + (tr ? '' : ' checked') + '> flat</label> &nbsp; <label><input type="radio" name="g" value="terrain"' + (tr ? ' checked' : '') + '> a terrain of tiles, harder row after row</label>');
      if (tr) {
        h += field('Tiles', num('scene.terrain.rows', 1) + ' rows × ' + num('scene.terrain.cols', 1) + ' columns of ' + num('scene.terrain.tile', 0.5) + ' m');
        h += '<div class="full viz-small viz-muted">How much of each kind of ground (columns are shared out by these weights), and the hardest row:</div>';
        KINDS.forEach(function (k) { h += field(KIND_LABEL[k], num('scene.terrain.kinds.' + k, 0.5)); });
        AMOUNTS.forEach(function (a) { h += field(a[1], num('scene.terrain.max.' + a[0], 0.01) + ' ' + a[2]); });
        var tl = (t.curriculum_terms || []).filter(function (c) { return c.term === 'terrain_levels'; })[0];
        h += field('Harder rows', '<label><input type="checkbox" class="rl-levels"' + (tl ? ' checked' : '') + '> move robots to harder rows as they succeed</label>' + (tl ? ' · start on rows 0 to ' + num('curriculum_terms.' + t.curriculum_terms.indexOf(tl) + '.params.start_rows', 1) : ''));
      }
      h += '</div><h4 class="rl-h">Materials</h4><div class="rl-form">' + field('Ground friction', num('scene.friction', 0.05)) + '</div>' +
        '<h4 class="rl-h">Objects, lights and sounds</h4><div style="padding:0 12px 12px">' + sceneItems(t) + '</div>';
    } else if (sub === 'rewards') {
      h += '<div style="padding:8px 12px"><table class="rl-tbl"><tr><th>term</th><th>weight</th><th>settings</th></tr>' +
        (t.rewards || []).map(function (r, i) { return '<tr><td>' + esc(r.name || r.term) + (r.name ? ' <span class="viz-muted viz-small">' + esc(r.term) + '</span>' : '') + '</td><td>' + num('rewards.' + i + '.weight', 'any', 110) + '</td><td class="viz-small viz-muted">' + esc(r.params ? JSON.stringify(r.params) : '') + '</td></tr>'; }).join('') +
        '</table><div class="viz-small viz-muted" style="padding-top:6px">Add or remove terms in JSON; Check lists every term the catalog has.</div></div>';
    } else if (sub === 'events') {
      var push = event(t, 'interval', 'push'), xy = event(t, 'reset', 'random_xy'), yaw = event(t, 'reset', 'random_yaw'), jn = event(t, 'reset', 'joint_noise');
      h += '<div class="rl-form">' + field('Pushes', '<label><input type="checkbox" class="rl-ev" data-ev="interval/push"' + (push ? ' checked' : '') + '> shove the robots now and then</label>');
      if (push) { var pi = t.events.interval.indexOf(push); h += field('Every', pair('events.interval.' + pi + '.params.every_s', 1) + ' s') + field('Speed of a push', pair('events.interval.' + pi + '.params.speed', 0.1) + ' m/s'); }
      h += field('Facing', '<label><input type="checkbox" class="rl-ev" data-ev="reset/random_yaw"' + (yaw ? ' checked' : '') + '> each robot starts facing a random way</label>');
      h += field('Start place', '<label><input type="checkbox" class="rl-ev" data-ev="reset/random_xy"' + (xy ? ' checked' : '') + '> moved at random</label>' + (xy ? ' by ± ' + num('events.reset.' + t.events.reset.indexOf(xy) + '.params.range', 0.1) + ' m' : ''));
      h += field('Start pose', '<label><input type="checkbox" class="rl-ev" data-ev="reset/joint_noise"' + (jn ? ' checked' : '') + '> joints a little off the default pose</label>' + (jn ? ' by ± ' + num('events.reset.' + t.events.reset.indexOf(jn) + '.params.scale', 0.05) + ' rad' : '')) + '</div>';
    } else if (sub === 'training') {
      h += '<div class="rl-form">' + field('Training time', num('training.minutes', 1) + ' min') +
        field('Robots at once', '<input type="number" class="viz-in rl-num" data-p="training.environments" step="1">', 'empty: 4096 on an NVIDIA GPU, 256 on a CPU') +
        field('Network', '<input class="viz-in" data-p="training.hidden" data-list="1" style="width:140px">', 'layer sizes') +
        field('Learning rate', num('training.learning_rate', 0.0001)) + field('Exploration at first', num('training.init_std', 0.05), 'action noise of a new policy') +
        field('Seed', num('training.seed', 1)) + '</div>';
    } else {
      h += '<div class="rl-ed"><div class="rl-ed-wrap"></div><div class="rl-ed-msg viz-muted"></div></div>';
    }
    el.innerHTML = h + '</div>';
    el.querySelectorAll('[data-ss]').forEach(function (b) { b.onclick = function () { S.scenSub = b.getAttribute('data-ss'); remember(); paintScenPage(el); }; });
    bind(el, t, function () { changed(); paintStackOnly(); });
    if (sub === 'json') { el.querySelector('.rl-pane').style.overflow = 'hidden'; jsonEditor(el.querySelector('.rl-ed-wrap'), JSON.stringify(t, null, 1), function (v) { S.tasks[S.sel] = v; changed(); paintStackOnly(); }, el.querySelector('.rl-ed-msg')); }
    var to = el.querySelector('.rl-tout');
    if (to) { var x = timeOut(t); to.value = x ? (x.seconds || (x.params || {}).seconds || '') : ''; to.oninput = function () { var y = timeOut(t); if (!y) { y = { term: 'time_out' }; (t.terminations = t.terminations || []).unshift(y); } y.seconds = +to.value; changed(); paintStackOnly(); }; }
    el.querySelectorAll('input[name=g]').forEach(function (r) {
      r.onchange = function () {
        t.scene = t.scene || {};
        if (r.value === 'terrain' && !t.scene.terrain) t.scene.terrain = { tile: 8, rows: 10, cols: 16, resolution: 0.05, kinds: { flat: 1, rough: 1, slope_up: 1, slope_down: 1, stairs_up: 1, stairs_down: 1 }, max: { slope: 0.4, stairs: 0.18, rough: 0.05 } };
        if (r.value === 'flat') delete t.scene.terrain;
        changed(); paintScenPage(el); paintStackOnly();
      };
    });
    var lv = el.querySelector('.rl-levels');
    if (lv) lv.onchange = function () { t.curriculum_terms = (t.curriculum_terms || []).filter(function (c) { return c.term !== 'terrain_levels'; }); if (lv.checked) t.curriculum_terms.push({ term: 'terrain_levels', params: { start_rows: 2 } }); changed(); paintScenPage(el); };
    el.querySelectorAll('.rl-ev').forEach(function (c) {
      c.onchange = function () {
        var w = c.getAttribute('data-ev').split('/');
        t.events = t.events || {}; t.events[w[0]] = (t.events[w[0]] || []).filter(function (z) { return z.term !== w[1]; });
        if (c.checked) t.events[w[0]].push(w[1] === 'push' ? { term: 'push', params: { every_s: [8, 12], speed: [0.2, 0.5] } } : w[1] === 'random_xy' ? { term: 'random_xy', params: { range: 0.5 } } : w[1] === 'joint_noise' ? { term: 'joint_noise', params: { scale: 0.1 } } : { term: w[1] });
        changed(); paintScenPage(el);
      };
    });
    var ac = el.querySelector('.rl-addcmd');
    if (ac) ac.onclick = function () { t.commands = { lin_x: [0, 1], lin_y: [-0.3, 0.3], ang_z: [-1, 1], resample_s: [10, 10], still_share: 0.1 }; changed(); paintScenPage(el); };
    el.querySelectorAll('.rl-additem').forEach(function (b) {
      b.onclick = function () {
        var k = b.getAttribute('data-k'); t.scene = t.scene || {}; t.scene.items = t.scene.items || [];
        t.scene.items.push(k === 'prop' ? { kind: 'prop', model: '', size: [0.5, 0.5, 0.3], position: [2, 0, 0.15], collide: true } : k === 'light' ? { kind: 'light', type: 'sun', intensity: 3 } : { kind: 'sound', file: '', position: [0, 0, 1], loop: true });
        changed(); paintScenPage(el);
      };
    });
    el.querySelectorAll('.rl-delitem').forEach(function (b) { b.onclick = function () { t.scene.items.splice(+b.getAttribute('data-i'), 1); changed(); paintScenPage(el); }; });
    el.querySelectorAll('[data-p$=".model"]').forEach(function (inp) { inp.addEventListener('change', function () { paintScenPage(el); }); });
  }
  function sceneItems(t) {
    var items = get(t, 'scene.items') || [], assets = ctx.assets.list();
    var models = assets.filter(function (a) { return inFolder(a, 'models/') && /\.(obj|stl)$/i.test(a.name); }).map(function (a) { return a.name.split('/').pop(); });
    var sounds = assets.filter(function (a) { return /\.(mp3|wav|ogg)$/i.test(a.name); }).map(function (a) { return a.name; });
    var h = '<table class="rl-tbl"><tr><th>kind</th><th>what</th><th>where</th><th></th></tr>';
    items.forEach(function (it, i) {
      var b = 'scene.items.' + i + '.';
      var what = it.kind === 'prop' ? '<input class="viz-in" data-p="' + b + 'model" list="rl-models" style="width:200px" placeholder="a box, or an OBJ/STL in models/">' + (it.model ? '' : ' size ' + num(b + 'size.0', 0.05, 54) + num(b + 'size.1', 0.05, 54) + num(b + 'size.2', 0.05, 54) + ' m') + ' <label class="viz-small"><input type="checkbox" data-p="' + b + 'collide" data-bool="1"> robots collide with it</label>'
        : it.kind === 'sound' ? '<input class="viz-in" data-p="' + b + 'file" list="rl-sounds" style="width:220px" placeholder="a sound in the assets"> <label class="viz-small"><input type="checkbox" data-p="' + b + 'loop" data-bool="1"> loop</label>'
          : 'sun, intensity ' + num(b + 'intensity', 0.5);
      var where = it.position ? num(b + 'position.0', 0.1, 58) + num(b + 'position.1', 0.1, 58) + num(b + 'position.2', 0.1, 58) : '';
      h += '<tr><td>' + esc(it.kind) + '</td><td>' + what + '</td><td>' + where + '</td><td><button class="rl-x rl-delitem" data-i="' + i + '" title="remove">×</button></td></tr>';
    });
    h += '</table><datalist id="rl-models">' + models.map(function (m) { return '<option value="' + esc(m) + '">'; }).join('') + '</datalist><datalist id="rl-sounds">' + sounds.map(function (m) { return '<option value="' + esc(m) + '">'; }).join('') + '</datalist>' +
      '<div style="display:flex;gap:6px;margin-top:8px"><button class="viz-btn rl-additem" data-k="prop">+ Object</button><button class="viz-btn rl-additem" data-k="light">+ Light</button><button class="viz-btn rl-additem" data-k="sound">+ Sound</button></div>' +
      '<div class="viz-small viz-muted" style="margin-top:6px">Objects are boxes, or OBJ/STL models put in the project folder\'s models/ (' + esc(folder) + '/models/): they are in the physics (robots collide with them unless unticked) and in the 3D views. Lights show in the 3D views. Sounds are kept with the scenario for robots with microphones; they are not simulated yet.</div>';
    return h;
  }
  function paintStackOnly() {
    var st = ctx.el.querySelector('.rl-stack'); if (!st) return;
    st.querySelectorAll('[data-n]').forEach(function (d) { var n = d.getAttribute('data-n'), i = S.order.indexOf(n), tmp = document.createElement('div'); tmp.innerHTML = scenCard(n, i, { on: n === S.sel }); var nn = tmp.firstChild; nn.onclick = d.onclick; d.replaceWith(nn); });
  }

  // Settings ──────────────────────────────────────────────────────────────────────────────────────────────────────
  function paintSettings(body) {
    var s = S.settings;
    body.innerHTML = '<div class="rl-page"><div class="rl-pane"><h4 class="rl-h">This project</h4><div class="rl-form" style="max-width:820px">' +
      field('Project folder', '<code>' + esc(folder) + '/</code>', 'where runs keep tasks, robots, policies and views') +
      field('Train on', '<select class="viz-in" data-p="backend"><option>NVIDIA</option><option>Auto</option><option>CPU</option></select>', 'NVIDIA: a GPU worker (MuJoCo Warp); CPU: any worker, far fewer robots') +
      field('Robots in the 3D views', num('show', 1), 'how many of the training robots the 3D view shows') +
      field('Simulator truth', '<select class="viz-in" data-p="strict"><option value="warn">warn when the policy reads it</option><option value="strict">refuse it: only sensors feed the policy</option><option value="off">allow it</option></select>', 'exact values a real robot cannot know (a perfect height map)') +
      '</div><div class="viz-small viz-muted" style="padding:0 12px 12px">These apply to the runs started here (Check, Save, Training). How many robots train at once and for how long is each scenario\'s own (its Training page). Every policy is written as policy.pt and as ONNX, for deployment.</div></div></div>';
    if (s.backend == null) s.backend = P.backend || 'NVIDIA';
    if (s.strict == null) s.strict = 'warn';
    if (s.show == null) s.show = 3;
    bind(body, s, function () { remember(); });
    body.querySelectorAll('select[data-p]').forEach(function (sel) { sel.value = s[sel.getAttribute('data-p')]; sel.onchange = function () { s[sel.getAttribute('data-p')] = sel.value; remember(); }; });
  }

  // ── live training: what a row says ──────────────────────────────────────────────────────────────────────────────
  function trainRows(n) {
    var inp = ctx.input(ctx.ports()[0] || 'data') || { stream: [] };
    return (inp.stream || []).filter(function (s) { return s.channel === 'train' && s.data && (!n || s.data.scenario === n); }).map(function (s) { return s.data; });
  }
  // what a running training still has to do after the scenario it is on: [place in that line, how many] for scenario n
  function queuedAt(n) {
    if (!ctx.run.active) return null;
    var rows = trainRows(), r = rows[rows.length - 1], rest;
    if (r && Array.isArray(r.queue)) rest = r.queue.slice(r.stage || 1);
    else if (r && r.stages > 1) { var i = S.order.indexOf(r.scenario); rest = i < 0 ? [] : S.order.slice(i + 1, i + 1 + (r.stages - (r.stage || 1))); }
    else if (!r && S.queue && S.queueRun === ctx.run.id) rest = S.queue.slice(1);
    else rest = [];
    var k = rest.indexOf(n);
    return k < 0 ? null : [k + 1, rest.length];
  }
  function liveNow() { if (!ctx.run.active) return null; var rows = trainRows(); var r = rows[rows.length - 1]; return r ? liveFor(r.scenario) : null; }
  function liveFor(n) {
    if (!ctx.run.active) return null;
    var rows = trainRows(n), r = rows[rows.length - 1];
    if (!r) return null;
    var t = S.tasks[n] || {}, total = +r.of_minutes || +((t.training || {}).minutes) || 0, done = +r.minutes || 0;
    var g = r.gait || {}, terms = r.terms || {};
    var speed = g.speed_pct != null ? +g.speed_pct : (terms.track_lin_vel_xy != null ? 100 * terms.track_lin_vel_xy : null);
    var stats = [['Stays up', Math.round(r.success_pct || 0) + '%']];
    if (speed != null && t.commands) stats.push(['Keeps speed', Math.round(speed) + '%']);
    if (g.lift_cm != null) stats.push(['Feet lift', (+g.lift_cm).toFixed(0) + ' cm']);
    if (g.step_s != null) stats.push(['Step', (+g.step_s).toFixed(2) + ' s']);
    if (r.terrain_row != null) stats.push(['Row', (+r.terrain_row).toFixed(1) + ' / ' + (get(t, 'scene.terrain.rows') || '?')]);
    var key = function (x) { var gg = x.gait || {}, tt = x.terms || {}; return t.commands ? (gg.speed_pct != null ? +gg.speed_pct : 100 * (tt.track_lin_vel_xy || 0)) : +x.score || 0; };
    var past = rows.filter(function (x) { return x.minutes <= done - 3; }).slice(-1)[0], trend = null;
    if (past) { var d = key(r) - key(past); trend = d > 1.5 ? 'still improving' : d < -1.5 ? 'getting worse' : 'levelling off'; }
    var want = S.profile && S.profile.body && S.profile.body.step_height ? Math.round(100 * S.profile.body.step_height) : null;
    var words = ['Minute ' + Math.floor(done) + ' of ' + (total || '?') + '.', Math.round(r.success_pct || 0) + '% of the robots are still up when an attempt ends.'];
    if (speed != null && t.commands) words.push('They keep to the commanded speed ' + Math.round(speed) + '% of the way' + (g.lift_cm != null ? ', lifting their feet ' + (+g.lift_cm).toFixed(0) + ' cm' + (want ? ' (' + want + ' wanted)' : '') : '') + (g.step_s != null ? ' with steps of ' + (+g.step_s).toFixed(2) + ' s' : '') + '.');
    if (r.terrain_row != null) words.push('On average they are on row ' + (+r.terrain_row).toFixed(1) + ' of ' + (get(t, 'scene.terrain.rows') || '?') + '.');
    if (trend) words.push('Over the last 3 minutes: ' + trend + '.');
    return { name: n, row: r, rows: rows, pct: total ? Math.min(100, 100 * done / total) : 0, done: done, total: total, left: Math.max(0, total - done), stats: stats, words: words.join(' '), trend: trend };
  }
  function spark(rows, t) {
    if (rows.length < 2) return '';
    var W = 520, H = 90, x0 = rows[0].minutes, x1 = rows[rows.length - 1].minutes || 1, cs = ctx.colors();
    var line = function (f, col) { return '<polyline fill="none" stroke="' + col + '" stroke-width="1.8" points="' + rows.map(function (c) { return ((c.minutes - x0) / Math.max(1e-6, x1 - x0) * W).toFixed(1) + ',' + (H - Math.max(0, Math.min(100, f(c))) / 100 * H).toFixed(1); }).join(' ') + '"/>'; };
    var spd = function (c) { var g = c.gait || {}; return g.speed_pct != null ? g.speed_pct : 100 * ((c.terms || {}).track_lin_vel_xy || 0); };
    return '<svg width="100%" viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" style="display:block;height:90px;border:1px solid var(--line);border-radius:6px">' + line(function (c) { return c.success_pct; }, cs[1]) + (t.commands ? line(spd, cs[0]) : line(function (c) { return c.score; }, cs[0])) + '</svg>' +
      '<div class="viz-small viz-muted"><span style="color:' + cs[1] + '">— still up</span> &nbsp; <span style="color:' + cs[0] + '">— ' + (t.commands ? 'keeps speed' : 'score') + '</span></div>';
  }

  // ── the Training tab ────────────────────────────────────────────────────────────────────────────────────────────
  // While a scenario learns: how it is doing (tiles, warnings about bad trends, charts of every number the training
  // sends), what it was started with, and Stop; its robots are in the flow's own 3D view (Scene and robots), which the
  // dashboard keeps fed while the page is open. When nothing trains: pick the scenarios to train, and the history of
  // each trained one (its charts from training.csv).
  // Only what the task has is shown: the walking panels (speed, gait, terrain) appear for tasks that report them; a
  // task with hands or tools shows its own success, score and reward terms.
  function paintDialog() { }
  var TR = { lastWatch: 0, hist: {} };
  // the training robots are sent only while someone watches: while a run is going, an open dashboard says so every 5 s
  function watchTraining() {
    var now = Date.now();
    if (ctx.run.active && ctx.send && now - TR.lastWatch > 5000) { TR.lastWatch = now; ctx.send('control', { watch: true }, { node: node }).catch(function () { }); }
  }
  function streamOf(ch, n) {
    var inp = ctx.input(ctx.ports()[0] || 'data') || { stream: [] };
    return (inp.stream || []).filter(function (s) { return s.channel === ch && s.data && (!n || s.data.scenario === n); });
  }
  function planOf(n) { var p = streamOf('plan', n); return p.length ? p[p.length - 1].data : null; }
  // history: training.csv of a trained scenario, as the same rows the live training sends
  function csvRows(text) {
    var lines = String(text || '').replace(/\r/g, '').split('\n').filter(Boolean);
    if (lines.length < 2) return [];
    var head = lines[0].split(','), num = function (v) { return v === '' || v == null ? null : +v; };
    return lines.slice(1).map(function (l) {
      var c = l.split(','), o = {}, terms = {}, g = {};
      head.forEach(function (h, i) { if (h.indexOf('r_') === 0) terms[h.slice(2)] = num(c[i]); else o[h] = num(c[i]); });
      ['speed_pct', 'alternate_pct', 'slip_cm_s', 'lift_cm', 'step_s'].forEach(function (k) { if (o[k] != null) g[k] = o[k]; });
      if (o.gait_steps_per_s != null) g.steps_per_s = o.gait_steps_per_s;
      if (o.walks != null) g.walks = !!o.walks;
      return { minutes: o.minutes, iteration: o.iteration, steps_m: (o.steps || 0) / 1e6, score: o.score, success_pct: o.success_pct, time_to_success: o.time_to_success_s,
        'return': o['return'], steps_per_s: o.steps_per_s, assist_pct: o.assist, std: o.std, kl: o.kl, lr: o.lr, terrain_row: o.terrain_row, gait: Object.keys(g).length ? g : null, terms: terms };
    });
  }
  function loadHist(n) {
    if (TR.hist[n]) return;
    TR.hist[n] = { rows: null };
    var a = ctx.assets.find([folder + '/policies/' + n + '/training.csv']);
    if (!a) { TR.hist[n].rows = []; paintTrainMain(); return; }
    ctx.assets.text(a).then(function (t) { TR.hist[n].rows = csvRows(t); TR.hist[n].path = a.name; paintTrainMain(); }, function () { TR.hist[n].rows = []; paintTrainMain(); });
  }
  // charts: lines over training minutes, with a shaded band where a value is good; hover shows the values at a minute
  var CH = {};
  function chart(id, rows, series, o) {
    o = o || {};
    var W = 600, H = o.h || 120, pad = 2, pts = rows.filter(function (r) { return r.minutes != null; });
    var vals = [];
    series.forEach(function (s) { pts.forEach(function (r) { var v = s.get(r); if (v != null && isFinite(v)) vals.push(+v); }); });
    var last = series.map(function (s) { for (var i = pts.length - 1; i >= 0; i--) { var v = s.get(pts[i]); if (v != null && isFinite(v)) return +v; } return null; });
    var fmt = o.fmt || function (v) { return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : Math.abs(v) >= 0.1 ? v.toFixed(2) : v.toPrecision(2); };
    var head = '<div class="rl-chh"><span>' + esc(o.title || series[0].label) + '</span><span>' + series.map(function (s, i) { return last[i] == null ? '' : '<b style="color:' + s.color + '">' + esc(fmt(last[i])) + (o.unit ? ' ' + esc(o.unit) : '') + '</b>'; }).join(' ') + '</span></div>';
    if (pts.length < 2 || !vals.length) return '<div class="rl-ch">' + head + '<div class="rl-chempty" style="height:' + H + 'px">' + (pts.length ? 'Waiting for more rows…' : 'No data yet') + '</div></div>';
    var lo = o.min != null ? Math.min(o.min, Math.min.apply(null, vals)) : Math.min.apply(null, vals), hi = o.max != null ? Math.max(o.max, Math.max.apply(null, vals)) : Math.max.apply(null, vals);
    if (o.band) { lo = Math.min(lo, o.band[0]); hi = Math.max(hi, Math.min(o.band[1], hi + (hi - lo) * 0.3 + 1e-9)); }
    if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
    var x0 = pts[0].minutes, x1 = pts[pts.length - 1].minutes || 1;
    var X = function (m) { return ((m - x0) / Math.max(1e-9, x1 - x0) * (W - 2 * pad) + pad).toFixed(1); };
    var Y = function (v) { return (H - pad - (v - lo) / (hi - lo) * (H - 2 * pad)).toFixed(1); };
    var svg = '<svg viewBox="0 0 ' + W + ' ' + H + '" preserveAspectRatio="none" style="height:' + H + 'px">';
    if (o.band) svg += '<rect x="0" width="' + W + '" y="' + Y(Math.min(hi, o.band[1])) + '" height="' + Math.max(0, Y(Math.max(lo, o.band[0])) - Y(Math.min(hi, o.band[1]))) + '" fill="var(--good)" opacity="0.12"/>';
    svg += '<line x1="0" x2="' + W + '" y1="' + Y(lo) + '" y2="' + Y(lo) + '" stroke="var(--line)" stroke-width="1"/>';
    series.forEach(function (s) {
      var seg = [], segs = [];
      pts.forEach(function (r) { var v = s.get(r); if (v == null || !isFinite(v)) { if (seg.length) segs.push(seg); seg = []; } else seg.push(X(r.minutes) + ',' + Y(+v)); });
      if (seg.length) segs.push(seg);
      segs.forEach(function (sg) { svg += '<polyline fill="none" stroke="' + s.color + '" stroke-width="1.8" vector-effect="non-scaling-stroke" points="' + sg.join(' ') + '"/>'; });
    });
    svg += '<line class="rl-chx" x1="-10" x2="-10" y1="0" y2="' + H + '" stroke="var(--ink-3)" stroke-width="1" vector-effect="non-scaling-stroke"/></svg>';
    CH[id] = { pts: pts, series: series, fmt: fmt, unit: o.unit || '' };
    return '<div class="rl-ch" data-ch="' + id + '">' + head + '<div class="rl-chbox">' + svg + '<div class="rl-chax"><span>' + esc(fmt(hi)) + '</span><span>' + esc(fmt(lo)) + '</span></div><div class="rl-chtip"></div></div>' +
      '<div class="rl-chfoot"><span>min ' + Math.floor(x0) + '</span>' + (series.length > 1 ? '<span>' + series.map(function (s) { return '<i style="background:' + s.color + '"></i>' + esc(s.label); }).join(' ') + '</span>' : '') + '<span>' + Math.floor(x1) + '</span></div></div>';
  }
  function wireCharts(el) {
    el.querySelectorAll('[data-ch]').forEach(function (c) {
      var box = c.querySelector('.rl-chbox'), tip = c.querySelector('.rl-chtip'), ln = c.querySelector('.rl-chx');
      box.onmousemove = function (e) {
        var D = CH[c.getAttribute('data-ch')]; if (!D) return;
        var rc = box.getBoundingClientRect(), f = Math.max(0, Math.min(1, (e.clientX - rc.left) / rc.width));
        var m = D.pts[0].minutes + f * (D.pts[D.pts.length - 1].minutes - D.pts[0].minutes), best = D.pts[0];
        D.pts.forEach(function (r) { if (Math.abs(r.minutes - m) < Math.abs(best.minutes - m)) best = r; });
        ln.setAttribute('x1', (f * 600).toFixed(1)); ln.setAttribute('x2', (f * 600).toFixed(1));
        tip.innerHTML = 'min ' + best.minutes.toFixed(1) + D.series.map(function (s) { var v = s.get(best); return v == null ? '' : ' · <b style="color:' + s.color + '">' + esc(D.fmt(+v)) + (D.unit ? ' ' + esc(D.unit) : '') + '</b>' + (D.series.length > 1 ? ' ' + esc(s.label) : ''); }).join('');
        tip.style.display = 'block'; tip.style.left = Math.min(rc.width - 150, Math.max(0, e.clientX - rc.left + 8)) + 'px';
      };
      box.onmouseleave = function () { tip.style.display = 'none'; ln.setAttribute('x1', -10); ln.setAttribute('x2', -10); };
    });
  }
  function colorAt(i) { var cs = ctx.colors ? ctx.colors() : ['#4f6bed', '#10b981', '#f59e0b', '#ef4444', '#8b5cf6', '#06b6d4']; return cs[i % cs.length]; }
  function termLabel(k) { return String(k).replace(/_/g, ' '); }
  function fmtN(v) { v = +v; if (!isFinite(v)) return '–'; var a = Math.abs(v); return a >= 1000 ? Math.round(v).toLocaleString() : a >= 10 ? v.toFixed(1) : a >= 0.01 ? v.toFixed(3) : a === 0 ? '0' : v.toExponential(1); }

  // bad trends, from the rows: what to look at before the training spends more time
  function trends(rows, plan, t) {
    var out = [], r = rows[rows.length - 1]; if (!r || rows.length < 5) return out;
    var at = function (min) { var b = null; rows.forEach(function (x) { if (x.minutes <= min) b = x; }); return b; };
    var total = +((plan && plan.training && plan.training.minutes) || (t.training || {}).minutes || 0);
    var past10 = at(r.minutes - 10), past5 = at(r.minutes - 5);
    var peak = Math.max.apply(null, rows.map(function (x) { return +x.success_pct || 0; }));
    if (past10 && r.minutes > 12 && (+r.score || 0) < 90 && (+r.score || 0) - (+past10.score || 0) < 2) out.push(['warn', 'The score has not improved for 10 minutes (' + Math.round(r.score || 0) + '%). More time may not help: look at the reward terms, the commands or how hard the world is.']);
    if (past5 && peak - (+r.success_pct || 0) > 15 && r.minutes > 5) out.push(['bad', 'Fewer robots stay up than before: ' + Math.round(r.success_pct || 0) + '%, down from ' + Math.round(peak) + '%. Learning may have gone wrong (too large updates, or a harder stage of the curriculum).']);
    var g = r.gait;
    if (g && g.walks === false && rows.slice(-Math.min(rows.length, 30)).filter(function (x) { return x.gait && x.gait.walks === false; }).length >= Math.min(rows.length, 30) * 0.8 && r.minutes > 10)
      out.push(['warn', 'The steps are not a walk yet' + (g.problems && g.problems.length ? ': ' + g.problems.join('; ') : '') + '. Its score counts half until they are.']);
    var init = +((plan && plan.training && plan.training.init_std) || (t.training || {}).init_std || 1);
    if (r.std != null && r.minutes > 20 && +r.std > init * 0.9) out.push(['warn', 'It still explores as much as at the start (noise ' + (+r.std).toFixed(2) + '): it has not found what earns its rewards. Check that the rewards can be reached.']);
    if (r.std != null && +r.std < 0.05 && (+r.score || 0) < 50) out.push(['warn', 'It has almost stopped exploring (noise ' + (+r.std).toFixed(3) + ') with a low score: it may be stuck on a poor way of doing the task.']);
    var dk = +((plan && plan.training && plan.training.desired_kl) || 0.01), spikes = rows.slice(-20).filter(function (x) { return x.kl != null && +x.kl > dk * 4; }).length;
    if (spikes >= 3) out.push(['warn', 'The policy changes in large jumps (update size above ' + (dk * 4).toFixed(3) + ' ' + spikes + ' times lately): learning may be unstable. A lower learning rate helps.']);
    if (r['return'] != null && !isFinite(+r['return'])) out.push(['bad', 'The rewards are not numbers any more (NaN): stop it and look at the reward terms.']);
    if (r.motors && r.motors.groups) Object.keys(r.motors.groups).forEach(function (k) { var x = r.motors.groups[k]; if (x.at_limit_pct > 20) out.push(['warn', groupLabel(k) + ' motors are at their torque limit ' + x.at_limit_pct + '% of the time: the robot may be too weak for what it is asked.']); });
    if (total && r.minutes > total * 0.5 && (+r.success_pct || 0) < 20) out.push(['bad', 'Past half of its time, only ' + Math.round(r.success_pct || 0) + '% of the attempts succeed.']);
    return out;
  }

  function paintTrain(body) {
    body.innerHTML = '<div class="rl-tr"><div class="rl-tr-side"></div><div class="rl-tr-main"><div class="rl-tr-top"></div>' +
      '<div class="rl-tr-grid"><div class="rl-3d rl-tr-3d" title="Drag its bottom-right corner to make it taller" style="display:none;height:' + (+(S.settings || {}).trainH || 560) + 'px"></div><div class="rl-tr-right"><div class="rl-tr-tiles"></div><div class="rl-tr-chart"></div></div></div><div class="rl-tr-more"></div></div></div>';
    paintTrainSide(); paintTrainMain();
  }
  function trainBusy() { return ctx.run.active || S.busy; }
  // the scenario the page shows: the one learning now, or the one picked in the history
  function trainShown() {
    var L = liveNow();
    if (S.trainView && (!L || S.trainView !== L.name)) return { n: S.trainView, live: false };
    if (L) return { n: L.name, live: true, L: L };
    var rows = trainRows(), r = rows[rows.length - 1];
    if (r && ctx.run.active) return { n: r.scenario, live: true };
    return { n: null, live: false };
  }
  function paintTrainSide() {
    var el = ctx.el.querySelector('.rl-tr-side'); if (!el) return;
    var busy = trainBusy(), L = liveNow(), sh = trainShown();
    var picked = S.order.filter(function (n) { return S.pick.indexOf(n) >= 0; });
    var h = '';
    if (!busy) {
      h += '<h4 class="rl-h">Train</h4><div class="rl-trpick">';
      S.order.forEach(function (n, i) { h += '<label class="rl-pick"><input type="checkbox" data-pick="' + esc(n) + '"' + (S.pick.indexOf(n) >= 0 ? ' checked' : '') + '><span>' + (i + 1) + ' · ' + esc(n) + '</span></label>'; });
      var first = picked[0], before = first ? S.order[S.order.indexOf(first) - 1] : null;
      h += '</div><div class="rl-form rl-trform">' +
        field('Start from', '<select class="viz-in rl-from"><option value="continue">' + esc(before ? 'the policy of ' + before : (first ? first + '\'s own policy, if any' : 'the last policy')) + '</option><option value="fresh">a new policy</option></select>') +
        field('Train on', '<select class="viz-in rl-be"><option>NVIDIA</option><option>Auto</option><option>CPU</option></select>') + '</div>' +
        '<div style="padding:0 12px 8px"><button class="viz-btn primary rl-go" style="width:100%"' + (!picked.length || changes() ? ' disabled' : '') + '>' + (picked.length ? 'Train ' + esc(picked.join(' → ')) : 'Pick a scenario') + '</button>' +
        (changes() ? '<div class="viz-small" style="color:var(--warn);margin-top:6px">Save your changes first: training uses the saved files.</div>' : '') +
        (function () { var again = picked.filter(function (n) { var c = S.cards[n]; return c && c.scores; }); return again.length ? '<div class="viz-small" style="color:var(--warn);margin-top:6px">' + esc(again.join(', ')) + (again.length > 1 ? ' are' : ' is') + ' trained already: training again replaces ' + (again.length > 1 ? 'their policies' : 'its policy') + '.</div>' : ''; })() +
        '<div class="viz-small viz-muted" style="margin-top:6px">Each scenario continues from the policy of the one before it.</div></div>';
    } else {
      var rows = trainRows(), r = rows[rows.length - 1], line = r && Array.isArray(r.queue) ? r.queue : (S.queueRun === ctx.run.id && S.queue ? S.queue : []);
      h += '<h4 class="rl-h">This run</h4><div style="padding:0 12px 8px">';
      line.forEach(function (n, i) {
        var stg = r ? (r.stage || 1) - 1 : -1, st = i < stg ? 'done' : i === stg ? 'now' : 'waits';
        h += '<div class="rl-trq ' + { done: 'rl-st-done', now: 'rl-st-run', waits: 'rl-st-todo' }[st] + '">' + (st === 'now' ? spin() : st === 'done' ? '✓ ' : '') + esc(n) + (st === 'now' && L ? ' <span class="viz-muted">· ' + Math.floor(L.done) + ' of ' + L.total + ' min</span>' : '') + '</div>';
      });
      if (!line.length) h += '<div class="viz-muted viz-small">' + spin() + (ctx.run.status === 'queued' ? 'Waiting for a worker…' : 'Getting ready on the worker…') + '</div>';
      h += '<div class="rl-trstop"><button class="viz-btn rl-fin" title="Ends this scenario now and keeps its best policy; the next one in line starts">Finish this scenario</button>' +
        '<button class="viz-btn rl-stopall" title="Ends this scenario now, keeps its best policy, and trains none of the others in line">Stop, keep the best policy</button></div>' +
        '<div class="viz-small viz-muted">Both keep the best policy so far, as when its time is up.</div></div>';
    }
    h += '<h4 class="rl-h">History</h4><div class="rl-trhist">';
    S.order.forEach(function (n) {
      var c = S.cards[n], on = sh.n === n && !sh.live, tr = c && c.training, now = L && L.name === n;
      if (now) { h += '<div class="rl-trh rl-st-run">' + spin() + '<b>' + esc(n) + '</b><span class="viz-muted"> · training now</span></div>'; return; }
      if (!c || !c.scores) { h += '<div class="rl-trh rl-st-todo"><b>' + esc(n) + '</b><span class="viz-muted"> · not trained</span></div>'; return; }
      h += '<div class="rl-trh rl-st-done' + (on ? ' on' : '') + '"><div><b>' + esc(n) + '</b> <span class="viz-muted">· ' + Math.round(c.scores.score || 0) + '%' + (tr ? ' · ' + Math.round(tr.minutes || 0) + ' min' : '') + '</span></div>' +
        '<div class="viz-small viz-muted">' + esc(c.made || '') + (tr && tr.device ? ' · ' + esc(String(tr.device).replace(/ \(.*\)$/, '')) : '') + '</div>' +
        '<div class="rl-trhb"><button class="viz-btn rl-hch" data-h="' + esc(n) + '">Charts</button></div></div>';
    });
    h += '</div><div class="rl-stleg" style="padding:8px 12px"><span><i class="r"></i>training</span><span><i class="d"></i>trained</span><span><i class="t"></i>to train</span></div>';
    el.innerHTML = h;
    el.querySelectorAll('[data-pick]').forEach(function (c) { c.onchange = function () { var n = c.getAttribute('data-pick'); S.pick = S.pick.filter(function (x) { return x !== n; }); if (c.checked) S.pick.push(n); S.pickedByHand = true; remember(); paintTrainSide(); }; });
    var fr = el.querySelector('.rl-from'); if (fr) { fr.value = S.startMode; fr.onchange = function () { S.startMode = fr.value; remember(); }; }
    var be = el.querySelector('.rl-be'); if (be) { be.value = S.settings.backend || P.backend || 'NVIDIA'; be.onchange = function () { S.settings.backend = be.value; remember(); }; }
    var go = el.querySelector('.rl-go');
    if (go) go.onclick = function () {
      var list = S.order.filter(function (n) { return S.pick.indexOf(n) >= 0; }); if (!list.length) return;
      var i = S.order.indexOf(list[0]); S.queue = list.slice(); S.queuePending = true; S.trainView = null; remember();
      start({ action: 'Train', train: list.join(', '), after: S.startMode === 'continue' && i > 0 ? S.order[i - 1] : '', start: S.startMode === 'fresh' ? 'Start over' : 'Continue', backend: S.settings.backend || P.backend || 'NVIDIA', show: S.settings.show || 3 }, 'Training ' + list.join(' → '));
    };
    var fin = el.querySelector('.rl-fin'); if (fin) fin.onclick = function () { ctx.send('control', { control: 'finish now' }, { node: node }).then(function () { flash('Finishing this scenario: its best policy is kept'); }, function (e) { flash(e.message); }); };
    var sa = el.querySelector('.rl-stopall'); if (sa) sa.onclick = function () { ctx.send('control', { control: 'finish now', rest: 'skip' }, { node: node }).then(function () { flash('Stopping: the best policy so far is kept'); }, function (e) { flash(e.message); }); };
    el.querySelectorAll('.rl-hch').forEach(function (b) { b.onclick = function () { var n = b.getAttribute('data-h'); S.trainView = n; remember(); loadHist(n); paintTrainSide(); paintTrainMain(); }; });
  }
  function paintTrainMain() {
    var top = ctx.el.querySelector('.rl-tr-top'); if (!top) return;
    var right = ctx.el.querySelector('.rl-tr-tiles'), more = ctx.el.querySelector('.rl-tr-more'), chartEl = ctx.el.querySelector('.rl-tr-chart');
    var sh = trainShown(), n = sh.n, t = S.tasks[n] || {}, c = S.cards[n];
    var rows = !n ? [] : sh.live ? trainRows(n) : ((TR.hist[n] || {}).rows || []);
    if (n && !sh.live) loadHist(n);
    var plan = n ? planOf(n) : null, r = rows[rows.length - 1];
    // the line at the top
    var L = sh.live ? liveFor(n) : null, total = +((plan && plan.training && plan.training.minutes) || (t.training || {}).minutes || 0);
    var h = '';
    if (!n) h = '<div class="rl-trhead"><b>Training</b><span class="viz-muted">Nothing is training. Pick scenarios on the left and press Train, or open a trained one in the history.</span></div>';
    else if (sh.live) h = '<div class="rl-trhead"><span class="rl-b run">' + spin() + 'training</span><b>' + esc(n) + '</b><span class="viz-muted">' + (r ? 'minute ' + Math.floor(r.minutes) + ' of ' + (total || '?') + ' · ' + (+r.steps_m || 0).toFixed(0) + 'M steps · ' + Math.round((r.steps_per_s || 0) / 1000) + 'k steps a second' : 'starting…') + '</span>' +
      '</div><div class="rl-bar" style="margin:6px 0 0"><i style="width:' + (L ? L.pct.toFixed(1) : 0) + '%"></i></div>';
    else h = '<div class="rl-trhead"><span class="rl-b good">trained · ' + Math.round(((c || {}).scores || {}).score || 0) + '%</span><b>' + esc(n) + '</b><span class="viz-muted">' + esc((c && c.made) || '') + (c && c.training ? ' · ' + Math.round(c.training.minutes || 0) + ' min · ' + (c.training.steps_m || 0) + 'M steps' : '') + ' · from ' + esc(((TR.hist[n] || {}).path) || 'training.csv') + '</span>' +
      (ctx.run.active ? '<button class="viz-btn rl-trlive">Back to the training going on</button>' : '') + '</div>';
    top.innerHTML = h;
    var b3 = ctx.el.querySelector('.rl-tr-3d');
    var grid3 = ctx.el.querySelector('.rl-tr-grid'); if (grid3) grid3.classList.toggle('no3d', !sh.live);
    if (b3) {
      b3.style.display = sh.live ? '' : 'none';
      if (sh.live) { trainViewer().attach(b3); trainTerrain(n); }
      if (!b3._ro && window.ResizeObserver) {      // (its height, as dragged, is kept for next time)
        b3._ro = new ResizeObserver(function () { var hh = Math.round(b3.offsetHeight); if (hh > 100 && hh !== +(S.settings.trainH || 0)) { S.settings.trainH = hh; clearTimeout(b3._t); b3._t = setTimeout(remember, 400); } });
        b3._ro.observe(b3);
      }
    }
    var bl = top.querySelector('.rl-trlive'); if (bl) bl.onclick = function () { S.trainView = null; remember(); paintTrainSide(); paintTrainMain(); };
    chartEl.innerHTML = '';
    if (!n) { right.innerHTML = ''; more.innerHTML = ''; return; }
    if (!sh.live && (TR.hist[n] || {}).rows === null) { right.innerHTML = '<div class="viz-pad viz-muted">' + spin() + 'Reading its training.csv…</div>'; more.innerHTML = ''; return; }
    if (!rows.length) { right.innerHTML = '<div class="viz-pad viz-muted">' + (sh.live ? spin() + 'The first numbers come after the first iterations.' : 'This policy has no training.csv (it was trained before the file was kept).') + '</div>'; more.innerHTML = ''; return; }
    // tiles: what every task has, then what this one reports
    var g = r.gait || {}, tracks = !!t.commands && (g.speed_pct != null || (r.terms || {}).track_lin_vel_xy != null);
    var tiles = [['Success', Math.round(r.success_pct || 0) + '%', 'attempts that end well'], ['Score', Math.round(r.score || 0) + '%', 'what the policy is kept by']];
    if (tracks && g.speed_pct != null) tiles.push(['Keeps speed', Math.round(g.speed_pct) + '%', 'how well it follows the commands']);
    if (g.walks != null) tiles.push(['Gait', g.walks ? 'walks' : 'not yet', g.steps_per_s != null ? (+g.steps_per_s).toFixed(1) + ' steps a second' : '']);
    if (r.terrain_row != null) tiles.push(['Terrain row', (+r.terrain_row).toFixed(1), 'of ' + (get(t, 'scene.terrain.rows') || '?') + ', harder further on']);
    if (r.assist_pct) tiles.push(['Help', Math.round(r.assist_pct) + '%', 'of its weight, going down']);
    if (tiles.length < 4 && r['return'] != null) tiles.push(['Return', (+r['return']).toFixed(2), 'reward an attempt']);
    var rh = '<div class="rl-tiles" style="grid-template-columns:repeat(2,minmax(0,1fr));padding:0">' + tiles.slice(0, 4).map(function (x) { return '<div class="rl-tile"><div class="l">' + esc(x[0]) + '</div><div class="rl-big' + (x[1] === 'walks' ? ' good' : x[1] === 'not yet' ? ' warn' : '') + '">' + esc(x[1]) + '</div><div class="viz-small viz-muted">' + esc(x[2]) + '</div></div>'; }).join('') + '</div>';
    var tw = trends(rows, plan, t);
    rh += tw.length ? tw.map(function (w) { return '<div class="rl-note ' + w[0] + '" style="margin:8px 0 0">' + esc(w[1]) + '</div>'; }).join('') : '<div class="rl-note" style="margin:8px 0 0">No bad trend so far.' + (L && L.trend ? ' Over the last 3 minutes: ' + esc(L.trend) + '.' : '') + '</div>';
    var main = [{ label: 'success', color: colorAt(1), get: function (x) { return x.success_pct; } }, { label: 'score', color: colorAt(0), get: function (x) { return x.score; } }];
    if (tracks) main.push({ label: 'keeps speed', color: colorAt(2), get: function (x) { var gg = x.gait || {}; return gg.speed_pct != null ? gg.speed_pct : null; } });
    CH = {};
    right.innerHTML = rh;
    chartEl.innerHTML = chart('main', rows, main, { title: 'Success · score' + (tracks ? ' · keeps speed' : ''), unit: '%', min: 0, max: 100, h: 170 }) +
      (rows.some(function (x) { return x.terrain_row != null; }) ? '<div style="margin-top:10px">' + chart('row', rows, [{ label: 'row', color: colorAt(0), get: function (x) { return x.terrain_row; } }], { title: 'Terrain row reached (of ' + (get(t, 'scene.terrain.rows') || '?') + ', harder further on)', min: 0, h: 90 }) + '</div>' : '');
    // more charts: learning, then what this task reports, then each reward term
    var m = '<div class="rl-sec2"><div><h4 class="rl-h" style="padding-left:0">Learning</h4><div class="rl-chgrid">' +
      chart('ret', rows, [{ label: 'return', color: colorAt(0), get: function (x) { return x['return']; } }], { title: 'Return (reward an attempt)' }) +
      chart('std', rows, [{ label: 'exploration', color: colorAt(4), get: function (x) { return x.std; } }], { title: 'Exploration (action noise)', min: 0 }) +
      chart('kl', rows, [{ label: 'update size', color: colorAt(3), get: function (x) { return x.kl; } }], { title: 'Update size (KL)', min: 0, band: [0, ((plan && plan.training && plan.training.desired_kl) || (t.training || {}).desired_kl || 0.01) * 2] }) +
      chart('lr', rows, [{ label: 'learning rate', color: colorAt(5), get: function (x) { return x.lr; } }], { title: 'Learning rate', min: 0 }) + '</div></div>';
    var hasGait = rows.some(function (x) { return x.gait && x.gait.steps_per_s != null; });
    if (hasGait || rows.some(function (x) { return x.terrain_row != null; })) {
      m += '<div><h4 class="rl-h" style="padding-left:0">Moving</h4><div class="rl-chgrid">';
      if (hasGait) m += chart('sps', rows, [{ label: 'steps a second', color: colorAt(4), get: function (x) { return (x.gait || {}).steps_per_s; } }], { title: 'Steps a second · a walk: 0.8 to 3.5', band: [0.8, 3.5], min: 0 }) +
        chart('alt', rows, [{ label: 'feet take turns', color: colorAt(4), get: function (x) { return (x.gait || {}).alternate_pct; } }], { title: 'Feet take turns · a walk: 80% or more', unit: '%', band: [80, 100], min: 0, max: 100 }) +
        chart('slip', rows, [{ label: 'slide', color: colorAt(3), get: function (x) { return (x.gait || {}).slip_cm_s; } }], { title: 'Feet slide while down · 10 cm/s at most', unit: 'cm/s', band: [0, 10], min: 0 }) +
        chart('lift', rows, [{ label: 'lift', color: colorAt(2), get: function (x) { return (x.gait || {}).lift_cm; } }], { title: 'Feet lift · 3 cm or more', unit: 'cm', band: [3, 1000], min: 0 });
      m += '</div></div>';
    }
    m += '</div>';
    var terms = Object.keys(r.terms || {});
    if (terms.length) {
      // the reward terms as a list: what it is paid for, then what costs it, each the largest first, with its course
      var wOf = {}; ((plan && plan.rewards) || t.rewards || []).forEach(function (x) { wOf[x.name || x.term] = +x.weight; });
      var spark = function (k, col) {
        var vs = rows.map(function (x) { return (x.terms || {})[k]; }).filter(function (v) { return v != null && isFinite(v); });
        if (vs.length < 2) return '<svg width="130" height="22"></svg>';
        var lo = Math.min.apply(null, vs), hi = Math.max.apply(null, vs), sp = hi - lo || 1;
        var pts = vs.map(function (v, i) { return (i / (vs.length - 1) * 128 + 1).toFixed(1) + ',' + (21 - (v - lo) / sp * 20).toFixed(1); }).join(' ');
        return '<svg width="130" height="22"><title>' + esc(termLabel(k) + ': from ' + fmtN(vs[0]) + ' to ' + fmtN(vs[vs.length - 1]) + ' (lowest ' + fmtN(lo) + ', highest ' + fmtN(hi) + ')') + '</title><polyline points="' + pts + '" fill="none" stroke="' + col + '" stroke-width="1.5"/></svg>';
      };
      var pos = terms.filter(function (k) { return !(wOf[k] < 0); }), neg = terms.filter(function (k) { return wOf[k] < 0; });
      var big = function (a, b) { return Math.abs((r.terms || {})[b]) - Math.abs((r.terms || {})[a]); };
      var line = function (k, col) { return '<div class="rl-term"><span>' + esc(termLabel(k)) + (wOf[k] != null ? ' <span class="viz-muted viz-small">× ' + wOf[k] + '</span>' : '') + '</span>' + spark(k, col) + '<span class="v">' + fmtN((r.terms || {})[k]) + '</span></div>'; };
      m += '<h4 class="rl-h" style="padding-left:0">Reward terms <span class="viz-muted" style="text-transform:none;letter-spacing:0;font-weight:400">· each one\'s mean a step, weighted, and how it went</span></h4><div class="rl-terms">' +
        (pos.length ? '<h5>What it is paid for</h5>' + pos.sort(big).map(function (k) { return line(k, 'var(--good, #22c55e)'); }).join('') : '') +
        (neg.length ? '<h5>What costs it</h5>' + neg.sort(big).map(function (k) { return line(k, 'var(--bad, #ef4444)'); }).join('') : '') + '</div>';
    }
    if (r.motors && r.motors.groups) m += '<h4 class="rl-h" style="padding-left:0">Motors (last seconds)</h4><table class="rl-tbl viz-small" style="max-width:640px"><tr class="viz-muted"><td></td><td style="text-align:right">peak torque</td><td style="text-align:right">at limit</td><td style="text-align:right">power</td></tr>' +
      Object.keys(r.motors.groups).map(function (k) { var x = r.motors.groups[k]; return '<tr><td>' + esc(groupLabel(k)) + '</td><td style="text-align:right">' + x.peak_torque_pct + '%</td><td style="text-align:right"' + (x.at_limit_pct > 5 ? ' class="rl-warn"' : '') + '>' + x.at_limit_pct + '%</td><td style="text-align:right">' + x.power_w + ' W</td></tr>'; }).join('') + '</table>';
    m += settingsOf(n, plan, t, c, sh.live);
    more.innerHTML = m;
    wireCharts(chartEl); wireCharts(more);
  }
  // what the training uses: as the run sent it (live), or the scenario as it is now with the card of its last training
  function settingsOf(n, plan, t, c, live) {
    var tr = (plan && plan.training) || t.training || {}, kv = [];
    var add = function (k, v) { if (v != null && v !== '') kv.push('<span>' + esc(k) + '</span><span>' + v + '</span>'); };
    if (plan) { add('Robots · device', esc(plan.robots + ' on ' + plan.device)); add('Inputs', esc(plan.inputs.policy + ' to the policy, ' + plan.inputs.critic + ' to the critic · ' + plan.joints + ' joints')); add('Started from', esc(plan.from ? plan.from + ' (' + plan.steps_before_m + 'M steps before)' : 'a new policy')); }
    else if (c && c.training) { add('Robots · device', esc(c.training.robots + ' on ' + c.training.device)); add('Ran', esc(Math.round(c.training.minutes) + ' min, ' + c.training.iterations + ' iterations, ' + c.training.steps_m + 'M steps, stopped: ' + c.training.stopped)); if (c.inputs) add('Inputs', esc(c.inputs.size + ' to the policy')); }
    add('Time', esc((tr.minutes || '?') + ' min'));
    add('Network', esc((tr.hidden || []).join(' · ') + ' · PPO'));
    add('Learning', esc('rate ' + tr.learning_rate + ' (' + (tr.schedule || 'fixed') + ', update size ' + tr.desired_kl + ') · exploration at first ' + tr.init_std + ' · entropy ' + tr.entropy));
    add('Each update', esc(tr.horizon + ' steps a robot · ' + tr.epochs + ' passes · ' + tr.minibatches + ' batches · γ ' + tr.gamma + ' · λ ' + tr.lam + ' · clip ' + tr.clip));
    add('Seed', esc(tr.seed != null ? tr.seed : 1));
    var rew = plan ? plan.rewards : (t.rewards || []).map(function (x) { return { name: x.name || x.term, weight: x.weight }; });
    add('Rewards', rew.map(function (x) { return '<span class="rl-rw' + (x.weight < 0 ? ' neg' : '') + '">' + esc(termLabel(x.name)) + ' ' + esc(x.weight) + '</span>'; }).join(' '));
    var cm = (plan && plan.commands) || t.commands;
    if (cm) add('Commands', esc(['lin_x', 'lin_y', 'ang_z'].filter(function (k) { return cm[k]; }).map(function (k) { return { lin_x: 'forward', lin_y: 'sideways', ang_z: 'turning' }[k] + ' ' + cm[k][0] + ' to ' + cm[k][1]; }).join(' · ') + (cm.still_share ? ' · ' + Math.round(cm.still_share * 100) + '% standing still' : '')));
    var ter = (plan && plan.terrain) || get(t, 'scene.terrain');
    add('World', esc(ter ? 'terrain of ' + ter.rows + ' × ' + ter.cols + ' tiles of ' + ter.tile + ' m: ' + Object.keys(ter.kinds || {}).filter(function (k) { return ter.kinds[k] > 0; }).map(function (k) { return KIND_LABEL[k] || k; }).join(', ') : 'flat ground'));
    var ev = (plan && plan.events) || (t.events ? { reset: (t.events.reset || []).map(function (e) { return e.term; }), interval: (t.events.interval || []).map(function (e) { return e.term; }) } : null);
    if (ev) add('Events', esc(Object.keys(ev).filter(function (k) { return (ev[k] || []).length; }).map(function (k) { return k + ': ' + ev[k].join(', '); }).join(' · ') || 'none'));
    var tm = (plan && plan.terminations) || (t.terminations || []).map(function (z) { return z.name || z.term; });
    add('Attempts end', esc(tm.join(', ')));
    var cu = (plan && plan.curriculum) || (t.curriculum_terms || []).map(function (z) { return z.term; });
    if (cu && cu.length) add('Curriculum', esc(cu.join(', ')));
    return '<h4 class="rl-h" style="padding-left:0">Settings of this training <span class="viz-muted" style="text-transform:none;letter-spacing:0;font-weight:400">· ' + (live ? 'as the run uses them' : 'the scenario as it is now, with its last training') + '</span></h4><div class="rl-kv rl-trset">' + kv.join('') + '</div>';
  }
  function paintTrainLive() { if (S.tab !== 'train' || !ctx.el.querySelector('.rl-tr')) return; paintTrainMain(); }
  // Test ──────────────────────────────────────────────────────────────────────────────────────────────────────────
  // one robot, driven by hand: the policy of one scenario in the world of another; what it does is scored as it goes
  var DRV = { held: {}, btn: { x: 0, y: 0, turn: 0 }, pad: { x: 0, y: 0, turn: 0 }, fast: false, padSeen: '', sent: '', at: 0, timer: null };
  var KEYMAP = { w: ['x', 1], arrowup: ['x', 1], s: ['x', -1], arrowdown: ['x', -1], a: ['turn', 1], arrowleft: ['turn', 1], d: ['turn', -1], arrowright: ['turn', -1], q: ['y', 1], e: ['y', -1] };
  function trained() { return S.order.filter(function (n) { return S.cards[n] && S.cards[n].scores; }); }
  function testDefaults() {
    var T = S.test, tr = trained();
    if (!T.policy || tr.indexOf(T.policy) < 0) T.policy = tr.indexOf('h1-walk') >= 0 ? 'h1-walk' : tr[tr.length - 1] || null;
    if (!T.place || S.order.indexOf(T.place) < 0) T.place = T.policy || S.order[0] || null;
    var kinds = placeKinds(T.place);
    if (kinds.length && kinds.indexOf(T.ground) < 0) T.ground = kinds.indexOf('stairs_up') >= 0 ? 'stairs_up' : kinds[0];
  }
  function placeKinds(n) { var k = get(S.tasks[n] || {}, 'scene.terrain.kinds') || {}; return KINDS.filter(function (x) { return k[x] > 0; }); }
  function driveVec() {
    var v = { x: DRV.btn.x + DRV.pad.x, y: DRV.btn.y + DRV.pad.y, turn: DRV.btn.turn + DRV.pad.turn };
    Object.keys(DRV.held).forEach(function (k) { var m = DRV.held[k]; v[m[0]] += m[1]; });
    ['x', 'y', 'turn'].forEach(function (a) { v[a] = Math.max(-1, Math.min(1, v[a])); });
    return v;
  }
  // what you ask now, in the robot's frame: forward and sideways speed (m/s), turning (rad/s), as the worker reads it
  function aimNow() {
    if (S.drv.phase !== 'live') return [0, 0, 0];
    var v = driveVec(), stick = !!(DRV.pad.x || DRV.pad.y || DRV.pad.turn), top = (+S.test.speed || 0.8) * (stick && !DRV.fast ? 0.5 : 1);
    return [v.x * top, v.y * top * 0.5, v.turn];
  }
  function sendDrive(force) {
    if (S.drv.phase !== 'live' || !ctx.send) return;
    var v = driveVec(), stick = !!(DRV.pad.x || DRV.pad.y || DRV.pad.turn), top = (+S.test.speed || 0.8) * (stick && !DRV.fast ? 0.5 : 1);
    var key = v.x + ',' + v.y + ',' + v.turn + ',' + top, moving = v.x || v.y || v.turn;
    if (!force && key === DRV.sent && (!moving || Date.now() - DRV.at < 650)) return;
    DRV.sent = key; DRV.at = Date.now();
    var msg = { x: v.x, y: v.y, turn: v.turn, speed: top, at: Date.now() };
    if (stick || DRV.wasStick) msg.stick = true;       // (a stick is a state: the worker keeps only its newest position)
    DRV.wasStick = stick;
    ctx.send('drive', msg, { node: node }).catch(function () { });
    hudCmd();
    ctx.el.querySelectorAll('.rl-pad [data-k]').forEach(function (b) { var k = b.getAttribute('data-k'), a = k.replace(/-?1$|0$/, ''), d = +k.slice(a.length); b.classList.toggle('on', a !== 'stop' && v[a] === d && d !== 0); });
  }
  window.addEventListener('keydown', function (e) {
    if (S.tab !== 'test' || S.drv.phase !== 'live') return;
    var t = e.target; if (t && (t.tagName === 'INPUT' || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA')) return;
    var k = String(e.key || '').toLowerCase();
    if (k === ' ') { e.preventDefault(); DRV.held = {}; DRV.btn = { x: 0, y: 0, turn: 0 }; sendDrive(true); return; }
    if (k === 'p') { e.preventDefault(); pushIt(); return; }
    if (!KEYMAP[k] || DRV.held[k]) return; e.preventDefault(); DRV.held[k] = KEYMAP[k]; sendDrive(true);
  });
  window.addEventListener('keyup', function (e) { var k = String(e.key || '').toLowerCase(); if (DRV.held[k]) { delete DRV.held[k]; sendDrive(true); } });
  window.addEventListener('blur', function () { if (Object.keys(DRV.held).length) { DRV.held = {}; sendDrive(true); } });
  setInterval(function () { sendDrive(false); }, 700);       // held: said again, so the robot stops when the page goes
  // A gamepad or joystick (the page reads it, ctx.gamepad): left stick forward, back and sideways, right stick turns,
  // RT held: the top speed, else half of it; A push, B stop, Y keep the drive as a test; d-pad: the camera behind,
  // above, to the left or to the right.
  var padOn = false;
  function padStart() { if (!padOn && ctx.gamepad) { padOn = true; ctx.gamepad(); } }
  function padAxis(v) { return Math.round((v || 0) * 20) / 20; }
  ctx.on('gamepad', function (m) {
    var pads = m.pads || [], p = pads.filter(function (x) { return x.axes.some(function (a) { return a; }) || x.buttons.some(function (b) { return b.pressed; }); })[0] || pads[0];
    var seen = p ? (p.id || 'Gamepad').replace(/\s*\(.*$/, '') : '';
    if (seen !== DRV.padSeen) { DRV.padSeen = seen; if (S.tab === 'test') hudPad(); }
    if (S.tab !== 'test' || S.drv.phase !== 'live' || !p) { DRV.pad = { x: 0, y: 0, turn: 0 }; return; }
    var ax = p.axes, bt = p.buttons, bv = function (i) { return bt[i] ? bt[i].value : 0; };
    DRV.pad = { x: padAxis(-ax[1]), y: padAxis(-ax[0]), turn: padAxis(-(ax[2] || 0)) };
    DRV.fast = bv(7) > 0.5;
    (m.pressed || []).filter(function (b) { return b.pad === p.index; }).forEach(function (b) {
      if (b.button === 0) pushIt();
      else if (b.button === 1) { DRV.held = {}; DRV.btn = { x: 0, y: 0, turn: 0 }; DRV.pad = { x: 0, y: 0, turn: 0 }; DRV.stopUntil = Date.now() + 400; flash('Stop'); }
      else if (b.button === 3) { var nm = 'drive-' + new Date().toISOString().slice(11, 19).replace(/:/g, ''); ctx.send('drive', { save: true, name: nm }, { node: node }).catch(function () { }); flash('Saving "' + nm + '"…'); }
      else if (b.button >= 12 && b.button <= 15) { var k = ['follow', 'overview', 'left', 'right'][b.button - 12]; if (TV) TV.view(k); flash({ follow: 'Camera: behind', overview: 'Camera: above', left: 'Camera: left side', right: 'Camera: right side' }[k]); }
    });
    if (DRV.stopUntil && Date.now() < DRV.stopUntil) DRV.pad = { x: 0, y: 0, turn: 0 };
    if (Date.now() - DRV.at > 120 || !(DRV.pad.x || DRV.pad.y || DRV.pad.turn)) sendDrive(false);
  });
  function hudPad() { var e = ctx.el.querySelector('.rl-hudpad'); if (!e) return; e.innerHTML = DRV.padSeen ? '<span class="viz-muted">🎮 ' + esc(DRV.padSeen) + ':</span> sticks move and turn · <kbd>RT</kbd> full speed · <kbd>A</kbd> push · <kbd>B</kbd> stop · <kbd>Y</kbd> save · d-pad cameras' : '<span class="viz-muted">🎮 A gamepad works too: press one of its buttons.</span>'; }
  function pushIt() { if (S.drv.phase === 'live' && ctx.send) { ctx.send('drive', { push: true, strength: +S.test.push || 0.8 }, { node: node }).catch(function () { }); flash('Pushed'); } }
  function flash(t) { var f = $('.rl-flash'); if (!f) return; f.textContent = t; f.classList.add('on'); clearTimeout(f._t); f._t = setTimeout(function () { f.classList.remove('on'); }, 1400); }
  // what the run sends on channel drive: poses, the ground, how it does
  function ingestDrive() {
    var inp = ctx.input(ctx.ports()[0] || 'data') || { stream: [] }, st = inp.stream || [], D = S.drv;
    if (st.length < D.n) D.n = 0;
    var changedPhase = false;
    for (var i = D.n; i < st.length; i++) {
      var it = st[i]; if (!it || it.channel !== 'drive' || !it.data) continue;
      var d = it.data;
      if (d.loading && D.phase !== 'live' && D.phase !== 'ended') { D.loading = d.loading; if (D.phase !== 'starting') { D.phase = 'starting'; changedPhase = true; } paintLoad(); }
      if (d.ready) { if (D.phase !== 'live') changedPhase = true; D.phase = 'live'; D.info = d; D.summary = null; D.loading = null; testViewer().clear(); if (S.drvStart) { S.drvStart = null; remember(); } }
      if (d.frames && d.frames.length) { if (D.phase !== 'live' && D.phase !== 'ended') { D.phase = 'live'; changedPhase = true; } testViewer().play(d.frames); }
      if (d.ground) testViewer().setGround(d.ground);
      if (d.props) testViewer().setProps(d.props);
      if (d.prop_poses) testViewer().moveProps(d.prop_poses);
      if (d.live) {
        D.live = d.live;
        if (d.live.cmd_at && d.live.cmd_at !== D.lastAt && d.live.cmd_at > 1e12) { D.lastAt = d.live.cmd_at; D.delay = (Date.now() - d.live.cmd_at) / 1000 + (TV && TV.delay ? TV.delay() : 0.35); }
      }
      if (d.event === 'fell' && i >= D.n) flash('It fell: back on its feet');
      if (d.saved) { if (D.saved.indexOf(d.saved) < 0) D.saved.push(d.saved); flash('Kept as test "' + d.saved + '"'); }
      if (d.ended) { D.phase = 'ended'; D.summary = d.summary; changedPhase = true; if (S.drvStart) { S.drvStart = null; remember(); } }
    }
    D.n = st.length;
    if (changedPhase) { paintHead(); if (S.tab === 'test') paintBody(); }
    else if (S.tab === 'test') paintTestLive();
    hudCmd();
  }
  // what you ask now, and what the robot is doing (it hears you about a second later, and the view shows it a little after)
  function cmdWords(v) {
    if (!v) return '–';
    var p = [];
    if (v[0] > 0) p.push('forward'); else if (v[0] < 0) p.push('back');
    if (v[1] > 0) p.push('to the left'); else if (v[1] < 0) p.push('to the right');
    if (v[2] > 0) p.push('turning left'); else if (v[2] < 0) p.push('turning right');
    return p.length ? p.join(', ') : 'standing';
  }
  function hudCmd() {
    var el = ctx.el.querySelector('.rl-hudcmd'); if (!el) return;
    var v = driveVec(), D = S.drv, L = D.live;
    el.innerHTML = '<div><span class="viz-muted">You:</span> <b>' + cmdWords([v.x, v.y, v.turn]) + '</b></div><div><span class="viz-muted">Robot:</span> <b>' + cmdWords(L && L.cmd) + '</b>' +
      (D.delay != null ? ' <span class="viz-muted">· ' + D.delay.toFixed(1) + ' s behind you</span>' : '') + '</div>';
  }
  function paintTest(body) {
    testDefaults();
    var T = S.test, D = S.drv, tr = trained(), kinds = placeKinds(T.place), r = ctx.run, busy = r.active || S.busy;
    var on = D.phase === 'live' && r.active, starting = D.phase === 'starting' && (r.active || (S.drvStart && Date.now() - S.drvStart < 30000));
    var seg = function (m, label) { return '<button data-mode="' + m + '" class="' + (T.mode === m ? 'on' : '') + '">' + label + '</button>'; };
    var opt = function (v, l, sel) { return '<option value="' + esc(v) + '"' + (v === sel ? ' selected' : '') + '>' + esc(l) + '</option>'; };
    var h = '<div class="rl-page"><div class="rl-tbar"><div class="rl-seg">' + seg('drive', 'Drive it') + seg('route', 'Follow a route') + seg('replay', 'Replay a drive') + '</div><span class="rl-sp"></span>';
    if (T.mode === 'drive') {
      var lock = on || starting ? ' disabled' : '';
      h += '<label class="viz-small viz-muted">Policy</label><select class="viz-in rl-tpol"' + lock + '>' + (tr.length ? tr.map(function (n) { return opt(n, n + ' · ' + Math.round(S.cards[n].scores.score || 0) + '%', T.policy); }).join('') : '<option>No trained policy yet</option>') + '</select>' +
        '<label class="viz-small viz-muted">Place</label><select class="viz-in rl-tplace"' + lock + '>' + S.order.map(function (n) { return opt(n, n === 'h1-walk' || !placeKinds(n).length ? n + ' · flat ground' : n + ' · its terrain', T.place); }).join('') + '</select>' +
        (kinds.length ? '<select class="viz-in rl-tground"' + lock + '>' + kinds.map(function (k) { return opt(k, KIND_LABEL[k] || k, T.ground); }).join('') + '</select><select class="viz-in rl-tdiff"' + lock + '>' + ['easy', 'medium', 'hard'].map(function (k) { return opt(k, k.charAt(0).toUpperCase() + k.slice(1), T.difficulty); }).join('') + '</select>' : '');
    }
    h += '</div>';
    if (T.mode !== 'drive') {
      h += '<div class="rl-card" style="margin:12px;padding:16px;max-width:720px"><h4 class="rl-h" style="padding:0 0 8px">' + (T.mode === 'route' ? 'Follow a route' : 'Replay a drive') + ' · being built</h4><div class="rl-say" style="padding:0">' +
        (T.mode === 'route' ? 'Lay a route on the ground (points, speeds, stops) or write a mission (walk to the stairs, climb, wait, come back): the robot is steered along it as a planner would, many times with different seeds, noise and motors, and each scenario gets its qualification tests and its verdict.' :
          'Play a drive you kept with Save as test, with exactly the same commands and pushes, to compare two policies or two sets of motors on the same job.' + (S.drives.length ? ' Your kept drives: ' + esc(S.drives.join(', ')) + '.' : ' You have not kept a drive yet.')) +
        '</div><div class="viz-small viz-muted" style="margin-top:8px">For now, drive the robot yourself in Drive it.</div></div></div>';
      body.innerHTML = h; bindTest(body); return;
    }
    h += '<div class="rl-tgrid"><div class="rl-3d rl-t3d"><div class="rl-flash"></div>';
    if (on) {
      h += '<div class="rl-hud"><b>Drive it</b><div><kbd>W</kbd><kbd>S</kbd> forward, back · <kbd>A</kbd><kbd>D</kbd> turn</div><div><kbd>Q</kbd><kbd>E</kbd> sideways · <kbd>Space</kbd> stop · <kbd>P</kbd> push</div><div class="viz-muted">Hold a key to keep going · tap it for a step</div><div class="viz-small"><b style="color:#5c8dff">━▶</b> where you ask it to go · <b style="color:#22c55e">━▶</b> where it goes</div><div class="rl-hudpad" style="max-width:300px"></div><div class="rl-hudcmd"></div></div>' +
        '<div class="rl-pad">' + [['turn', 1, '⟲', 'Turn left (A)'], ['x', 1, '▲', 'Forward (W)'], ['turn', -1, '⟳', 'Turn right (D)'], ['y', 1, '◀', 'Sideways left (Q)'], ['stop', 0, '■', 'Stop (Space)'], ['y', -1, '▶', 'Sideways right (E)'], [null], ['x', -1, '▼', 'Back (S)'], [null]].map(function (k) {
          return k[0] ? '<button class="viz-btn" data-k="' + k[0] + k[1] + '" title="' + k[3] + '">' + k[2] + '</button>' : '<span></span>';
        }).join('') + '</div>' +
        '<div class="rl-knobs"><div class="rl-row"><span class="viz-muted">Top speed</span><span class="rl-sp"></span><b class="rl-spv">' + (+T.speed).toFixed(1) + ' m/s</b></div><input type="range" class="rl-speed" min="0.2" max="1.5" step="0.1" value="' + T.speed + '">' +
        '<div class="rl-row"><span class="viz-muted">Push</span><span class="rl-sp"></span><b class="rl-puv">' + (+T.push).toFixed(1) + ' m/s</b></div><input type="range" class="rl-pushs" min="0.2" max="2" step="0.1" value="' + T.push + '">' +
        '<button class="viz-btn rl-push" style="width:100%;margin-top:4px">Push it</button></div>';
    } else {
      var why = !tr.length ? 'Train a scenario first: its policy is what you drive.' : '';
      h += '<div class="rl-tstart">' + (starting ? '<div class="rl-card rl-tload" style="width:min(460px,92%);padding:14px 16px;text-align:left">' + loadCard() + '</div>' :
        (D.phase === 'ended' && D.summary ? verdictCard(D.summary) : '') +
        '<div class="rl-say" style="max-width:420px;text-align:center">One robot, with the <b>' + esc(T.policy || '?') + '</b> policy, ' + (kinds.length ? 'on <b>' + esc(KIND_LABEL[T.ground] || T.ground) + '</b> (' + esc(T.difficulty) + ') of ' + esc(T.place) + '\'s terrain' : 'on flat ground') + '. You drive it with the keys or the pad; how it does is scored as it goes, and every drive can be kept as a test.</div>' +
        (why ? '<div class="viz-small" style="color:var(--warn)">' + why + '</div>' : '') +
        '<button class="viz-btn primary rl-go-drive"' + (busy || !tr.length ? ' disabled' : '') + '>' + (D.phase === 'ended' ? 'Drive again' : 'Start driving') + '</button>' +
        (busy && !starting ? '<div class="viz-small viz-muted">Another run is going on: driving starts when it ends.</div>' : '')) + '</div>';
    }
    h += '<div class="rl-tside">' + testCards() + '</div></div></div>';
    h += '</div>';
    body.innerHTML = h;
    var box = body.querySelector('.rl-t3d'), tv = testViewer(); tv.attach(box);
    if (!on && !D.live) tv.clear();
    bindTest(body); hudCmd(); hudPad();
    if (T.mode === 'drive') padStart();
  }
  function testCards() {
    var D = S.drv, L = D.live, on = D.phase === 'live' && ctx.run.active;
    var card = function (label, big, small, cls) { return '<div class="rl-tcard"><div class="viz-muted">' + label + '</div><div class="rl-tbig' + (cls ? ' ' + cls : '') + '">' + big + '</div><div class="viz-small viz-muted">' + small + '</div></div>'; };
    var dash = '–';
    var follow = L && L.follow_pct != null ? Math.round(L.follow_pct) + '%' : dash;
    var askDo = L ? 'asked ' + Math.hypot(L.asked[0], L.asked[1]).toFixed(2) + ' m/s · walks ' + Math.hypot(L.does[0], L.does[1]).toFixed(2) + ' m/s' +
      (L.steps_per_s != null ? '<br>' + L.steps_per_s.toFixed(1) + ' steps a second · feet slide ' + Math.round(L.slip_cm_s || 0) + ' cm/s' : '') : 'what you ask, and what it does';
    var steady = L ? (L.falls ? L.falls + ' fall' + (L.falls === 1 ? '' : 's') : 'No falls') : dash;
    var steadyS = L ? 'leaning ' + Math.round(L.tilt) + '° now, ' + Math.round(L.max_tilt) + '° at most · ' + L.pushes + ' push' + (L.pushes === 1 ? '' : 'es') + ' taken' : 'falls, lean and pushes';
    var eff = L && L.power_w != null ? Math.round(L.power_w) + ' W' : dash;
    var effS = L && L.busiest ? groupLabel(L.busiest.group) + ' work hardest: ' + Math.round(L.busiest.pct) + '% of their torque' + (L.energy_j_per_m ? ' · ' + Math.round(L.energy_j_per_m) + ' J per metre' : '') : 'power, and the motors working hardest';
    var mins = L ? Math.floor(L.seconds / 60) + ':' + ('0' + Math.floor(L.seconds % 60)).slice(-2) : '0:00';
    return card('Does what you ask', follow, askDo) + card('Steady', steady, steadyS, L && !L.falls ? 'good' : L && L.falls ? 'warn' : '') + card('Effort', eff, effS) +
      '<div class="rl-trec"><span class="viz-small">' + (on ? '<i class="rl-recdot"></i>Recording ' + mins : 'Every drive is recorded') + '</span></div>' +
      (on ? '<div class="rl-row" style="gap:6px"><input class="viz-in rl-tname" placeholder="name, such as stairs-and-turn" style="flex:1;min-width:0"><button class="viz-btn rl-tsave">Save as test</button></div>' +
        '<button class="viz-btn rl-tend" style="width:100%">End the drive</button>' : '') +
      (S.drv.saved.length ? '<div class="viz-small viz-muted">Kept as tests: ' + esc(S.drv.saved.join(', ')) + ' (in ' + esc(folder) + '/tests/drives/ when the drive ends)</div>' : '');
  }
  function paintTestLive() { var side = ctx.el.querySelector('.rl-tside'); if (!side || !S.drv.live) return; var a = document.activeElement, keep = a && a.classList && a.classList.contains('rl-tname') ? a.value : null; side.innerHTML = testCards(); if (keep != null) { var i = side.querySelector('.rl-tname'); i.value = keep; i.focus(); } bindSide(side); }
  function verdictCard(sm) {
    return '<div class="rl-card rl-verdict"><div class="rl-row"><b>The drive</b><span class="rl-b ' + (sm.falls ? 'warn' : 'good') + '">' + (sm.falls ? sm.falls + ' fall' + (sm.falls === 1 ? '' : 's') : 'no falls') + '</span><span class="rl-sp"></span><span class="viz-small viz-muted">' + Math.round(sm.seconds) + ' s · ' + sm.distance_m + ' m</span></div>' +
      '<div class="rl-say" style="padding:6px 0 0">' + esc((sm.words || '').replace(/^./, function (c) { return c.toUpperCase(); })) + '</div>' +
      '<div class="viz-small viz-muted" style="margin-top:6px">Followed your commands ' + (sm.follow_pct != null ? Math.round(sm.follow_pct) + '%' : '–') + ' · leaned at most ' + Math.round(sm.max_tilt) + '° · ' + (sm.energy_j_per_m ? Math.round(sm.energy_j_per_m) + ' J per metre' : 'energy: walk further to measure it') + '</div></div>';
  }
  function bindSide(side) {
    var sv = side.querySelector('.rl-tsave'); if (sv) sv.onclick = function () { var nm = (side.querySelector('.rl-tname').value || '').trim() || 'drive-' + new Date().toISOString().slice(11, 19).replace(/:/g, ''); ctx.send('drive', { save: true, name: nm }, { node: node }).catch(function () { }); side.querySelector('.rl-tname').value = ''; };
    var en = side.querySelector('.rl-tend'); if (en) en.onclick = function () { ctx.send('drive', { end: true }, { node: node }).catch(function () { }); flash('Ending the drive…'); };
  }
  function bindTest(body) {
    body.querySelectorAll('[data-mode]').forEach(function (b) { b.onclick = function () { S.test.mode = b.getAttribute('data-mode'); remember(); paintBody(); }; });
    var q = function (c) { return body.querySelector(c); };
    var ch = function (c, k) { var e = q(c); if (e) e.onchange = function () { S.test[k] = e.value; if (k === 'place') S.test.ground = null; remember(); paintBody(); }; };
    ch('.rl-tpol', 'policy'); ch('.rl-tplace', 'place'); ch('.rl-tground', 'ground'); ch('.rl-tdiff', 'difficulty');
    var go = q('.rl-go-drive');
    if (go) go.onclick = function () {
      var T = S.test; S.drv = { phase: 'starting', n: 0, live: null, summary: null, saved: [], note: '' };
      S.drvStart = Date.now(); remember();
      DRV.held = {}; DRV.btn = { x: 0, y: 0, turn: 0 }; DRV.sent = '';
      var inp = ctx.input(ctx.ports()[0] || 'data') || { stream: [] }; S.drv.n = (inp.stream || []).length;      // (what the run shown before sent is not this drive's)
      testViewer().clear();
      start({ action: 'Drive', drive_policy: T.policy, place: T.place, ground: T.ground || '', difficulty: T.difficulty, speed: +T.speed, drive_minutes: 15, backend: 'Auto' }, 'Starting a robot to drive');
      paintBody();
    };
    body.querySelectorAll('.rl-pad [data-k]').forEach(function (b) {
      var k = b.getAttribute('data-k'), a = k.replace(/-?1$|0$/, ''), d = +k.slice(a.length);
      var down = function (e) { e.preventDefault(); if (a === 'stop') { DRV.btn = { x: 0, y: 0, turn: 0 }; DRV.held = {}; } else DRV.btn[a] = d; sendDrive(true); };
      var up = function () { if (a !== 'stop' && DRV.btn[a] === d) { DRV.btn[a] = 0; sendDrive(true); } };
      b.addEventListener('pointerdown', down); b.addEventListener('pointerup', up); b.addEventListener('pointerleave', up); b.addEventListener('pointercancel', up);
    });
    var sp = q('.rl-speed'); if (sp) sp.oninput = function () { S.test.speed = +sp.value; q('.rl-spv').textContent = (+sp.value).toFixed(1) + ' m/s'; remember(); sendDrive(true); };
    var ps = q('.rl-pushs'); if (ps) ps.oninput = function () { S.test.push = +ps.value; q('.rl-puv').textContent = (+ps.value).toFixed(1) + ' m/s'; remember(); };
    var pb = q('.rl-push'); if (pb) pb.onclick = pushIt;
    var side = q('.rl-tside'); if (side) bindSide(side);
  }
  // ── buttons and runs ────────────────────────────────────────────────────────────────────────────────────────────
  function say(m) { S.msg = m; paintHead(); }
  function start(settings, what) {
    var params = {};
    params[node] = Object.assign({ scenarios: S.order.join(', '), backend: 'Auto', sensors: S.settings.strict || 'warn', show: S.settings.show || 3 }, settings);
    S.busy = true; S.msg = what + '…'; paintHead(); paintDialog();
    ctx.run({ params: params }).then(function () { S.busy = false; S.msg = ''; paintAll(); }, function (e) { S.busy = false; S.msg = e.message; paintAll(); });
  }
  $('.rl-check').onclick = function () { start({ action: 'Check' }, 'Checking the robot and the scenarios'); };
  $('.rl-save').onclick = function () {
    var ed = {};
    S.order.filter(dirty).forEach(function (n) { ed[n] = S.tasks[n]; });
    if (profileDirty()) ed.__profile__ = { path: S.profilePath, profile: S.profile };
    var md = motorsDirty();
    if (md.length) { ed.__actuators__ = {}; md.forEach(function (id) { ed.__actuators__[S.motorPath[id] || (folder + '/actuators/' + id + '.actuator.json')] = S.motors[id]; }); }
    start({ action: 'Save', edits: JSON.stringify(ed) }, 'Saving ' + Object.keys(ed).map(function (k) { return k === '__profile__' ? 'the robot profile' : k === '__actuators__' ? 'motors ' + md.join(', ') : k; }).join(', '));
  };
  // the dialog opens with the scenarios still to train picked (from the first one without a policy on), unless they were
  // picked by hand since the page opened: training again what is already trained is a choice, not the default
  function toTrain() {
    var i = S.order.findIndex(function (n) { var c = S.cards[n]; return !(c && c.scores); });
    return i < 0 ? S.order.slice(-1) : S.order.slice(i);
  }
  $('.rl-train').onclick = function () { if (!S.pickedByHand && !ctx.run.active) S.pick = toTrain(); S.tab = 'train'; remember(); paintAll(); };

  // Starting a drive takes a minute or two (a worker, the files, Python, the robot and the scene): each step as it goes,
  // with the time it has taken, so it never looks stuck. The page shows the view again for the new run: drvStart is kept.
  function loadCard() {
    var r = ctx.run, D = S.drv, st = r.status, secs = S.drvStart ? Math.max(0, Math.round((Date.now() - S.drvStart) / 1000)) : 0;
    var at = !r.active || st === 'queued' ? 0 : st === 'assigned' || st === 'starting' ? 1 : D.loading ? 3 : 2;
    var steps = ['Finding a worker for the drive', 'Bringing the robot, its policy and the scene to the worker', 'Starting Python on the worker', D.loading || 'Building the robot and the scene in MuJoCo'];
    return '<div class="rl-row" style="gap:10px"><b>Starting the drive</b><span class="rl-sp"></span><span class="viz-small viz-muted" style="font-variant-numeric:tabular-nums">' + Math.floor(secs / 60) + ':' + ('0' + secs % 60).slice(-2) + '</span></div>' +
      '<div style="display:flex;flex-direction:column;gap:8px;margin:12px 0 10px">' + steps.map(function (s, i) {
        var mark = i < at ? '<span style="color:var(--good, #22c55e);width:14px;text-align:center">✓</span>' : i === at ? spin() : '<span style="width:14px;text-align:center;opacity:.5">○</span>';
        return '<div style="display:flex;gap:9px;align-items:center;' + (i > at ? 'opacity:.5' : '') + '">' + mark + '<span>' + esc(s) + (i === at ? '…' : '') + '</span></div>';
      }).join('') + '</div>' +
      '<div class="viz-small viz-muted">It usually takes a minute or two. The robot appears here as soon as it is ready.</div>';
  }
  function paintLoad() { var e = ctx.el.querySelector('.rl-tload'); if (e) e.innerHTML = loadCard(); }
  setInterval(function () { if (S.tab === 'test' && S.drv.phase === 'starting') paintLoad(); }, 1000);
  function paintAll() { paintHead(); paintBody(); paintDialog(); }
  var lastLive = 0, trail = null, ours = false;
  function live() { lastLive = Date.now(); trail = null; paintHead(); paintStackOnly(); paintTrainLive(); }
  ctx.on('run', function () {
    // the run the Training dialog just started: its list of scenarios belongs to it
    if (S.queuePending && ctx.run.active && ctx.run.id) { S.queueRun = ctx.run.id; S.queuePending = false; remember(); }
    paintHead(); paintStackOnly(); if (S.tab === 'train') { paintTrainSide(); paintTrainMain(); }
    if (!ctx.run.active) { ours = true; load().then(function () { ours = false; }); }
    // a drive that was starting: the next step, or the run ended before the robot was ready
    if (S.drv.phase === 'starting') {
      if (!ctx.run.active && S.drvStart && Date.now() - S.drvStart > 30000) { S.drv.phase = 'idle'; S.drvStart = null; remember(); say('The drive stopped before the robot was ready: the run\'s log says why.'); }
      if (S.tab === 'test') paintBody();
    }
  });
  ctx.on('update', function () {
    ingestDrive(); ingestTrain();
    // the robots' poses stream at 5 Hz: repaint at most every 0.7 s, and once more after the last update
    if (Date.now() - lastLive >= 700) live(); else if (!trail) trail = setTimeout(live, 700);
  });
  paintAll();
  load().then(function () { ingestDrive(); ingestTrain(); });
  watchTraining(); setInterval(watchTraining, 5000);
}
