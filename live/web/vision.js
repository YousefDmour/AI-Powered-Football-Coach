"use strict";

const byId = id => document.getElementById(id);
const video = byId("vision-video");
const position = byId("vision-position");
const error = byId("vision-error");
let timeline;
let lastIndex = -1;

function trackingEvidence(frames, fps) {
  const prefix = [0];
  for (const frame of frames) {
    prefix.push(prefix[prefix.length - 1] + Number(frame.ball !== null));
  }
  return index => {
    const end = index + 1;
    const start = Math.max(0, end - Math.round(10 * fps));
    const observed = prefix[end] - prefix[start];
    const total = end - start;
    return {observed, total, duration: total / fps};
  };
}

let evidence;

const percent = (count, total) => total > 0 ? `${(100 * count / total).toFixed(1)}% (${count}/${total})` : "غير متاح؛ لا توجد عينة قابلة للقياس";

async function loadQuality(bundle) {
  const status = byId("quality-status");
  try {
    const response = await fetch("/vision/quality.json");
    if (response.status === 404) {
      status.textContent = "لا يتوفر تقرير جودة أو زمن معالجة موثّق لهذه الحزمة السابقة.";
      return;
    }
    if (!response.ok) throw new Error("Rejected quality report");
    const report = await response.json();
    if (report.schema !== "video_quality_report024" || report.scope !== "offline_entire_clip" ||
        report.source_sha256 !== bundle.source_sha256 || report.fps !== bundle.fps ||
        report.processed_frames !== bundle.frames.length ||
        report.source_start_frame !== bundle.frames[0].source_frame) throw new Error("Unbound report");
    const {timing, review, measurement_coverage: coverage} = report;
    if (!Number.isFinite(timing.end_to_end_wall_seconds) || timing.end_to_end_wall_seconds <= 0 ||
        !Number.isFinite(timing.processing_fps) || !Number.isFinite(timing.real_time_factor) ||
        typeof review.metrics_available !== "boolean") throw new Error("Invalid report");
    byId("quality-readings").hidden = false;
    byId("quality-source").textContent = `${report.clip_duration_seconds.toFixed(1)} ث · ${report.fps.toFixed(2)} إطار/ث تصوير`;
    byId("quality-wall").textContent = `${timing.end_to_end_wall_seconds.toFixed(1)} ثانية`;
    byId("quality-throughput").textContent = `${timing.processing_fps.toFixed(2)} إطار مُعالَج/ث`;
    byId("quality-factor").textContent = `${timing.real_time_factor.toFixed(2)}× · أكبر من 1 يعني أبطأ من المقطع`;
    byId("quality-ball-coverage").textContent = percent(coverage.ball.observed_frames, coverage.ball.total_frames);
    byId("quality-control-coverage").textContent = percent(coverage.control.assigned_frames, coverage.control.available_frames);
    if (!review.metrics_available) {
      status.textContent = "بانتظار مراجعة مرجعية مستقلة؛ دقة الكرة واللاعب المسيطر غير مقاسة.";
      byId("quality-ball-errors").textContent = "غير مقاسة";
      byId("quality-controller").textContent = "غير مقاسة";
      byId("quality-no-controller").textContent = "غير مقاسة";
      byId("quality-review-note").textContent = "لا تُستنتج الدقة من التغطية أو من توقعات النموذج نفسه.";
      return;
    }
    const independentHuman = review.reviewer_type === "human" && review.independent && review.blinded;
    status.textContent = independentHuman ? "نتائج عينة مراجَعة بشريًا بشكل مستقل ومعمّى."
      : review.reviewer_type === "assistant" ? "نتائج عينة راجعها المساعد؛ دليل تطويري يحتاج تحققًا بشريًا مستقلًا."
      : "نتائج عينة بشرية؛ شروط المراجعة المستقلة المعمّاة غير مكتملة.";
    const ball = review.ball;
    byId("quality-ball-errors").textContent = ball
      ? `مفقودة: ${percent(ball.missing, ball.visible_samples)} · خاطئة: ${percent(ball.wrong, ball.visible_samples)}` +
        (ball.not_visible_samples ? ` · رصد زائف: ${percent(ball.false_visible, ball.not_visible_samples)}` : "")
      : "لا توجد مراجع كرة قابلة للقياس";
    const controller = review.controller;
    byId("quality-controller").textContent = controller
      ? `${percent(controller.correct, controller.scorable_samples)} · خاطئ: ${controller.wrong} · غير محسوم: ${controller.abstained}`
      : "لا توجد مراجع سيطرة قابلة للقياس";
    const excluded = review.uncertain_excluded || {};
    const none = review.no_controller;
    byId("quality-no-controller").textContent = none
      ? percent(none.false_assignments, none.confirmed_samples)
      : "لا توجد مراجع مؤكدة لغياب المسيطر";
    byId("quality-review-note").textContent = `عدد إطارات العينة: ${review.reviewed_samples}. المستبعد من قياس الكرة: ${excluded.ball || 0}. خارج حالات السيطرة القابلة للقياس: ${excluded.controller || 0}. دقة المسيطر تحتسب الامتناع ضمن المقام. النتائج تخص العينة فقط.`;
  } catch {
    status.textContent = "تعذّر التحقق من ارتباط تقرير الجودة بهذا الفيديو؛ لم تُعرض أرقام التقرير.";
    byId("quality-readings").hidden = true;
  }
}

function renderAt(seconds, presented = false) {
  if (!timeline || !Number.isFinite(seconds)) return;
  const {fps, frames} = timeline;
  const index = Math.min(frames.length - 1, Math.max(0,
    presented ? Math.round(seconds * fps) : Math.floor(seconds * fps + 0.0001)
  ));
  if (index === lastIndex) return;
  lastIndex = index;
  const frame = frames[index];
  byId("team-a").textContent = frame.team_a;
  byId("team-b").textContent = frame.team_b;
  byId("unclassified").textContent = frame.unclassified;
  byId("vision-ball").textContent = frame.ball === null ? "غير معروف" : "رُصدت";
  const control = frame.possession;
  const names = {team_a: "الفريق الداكن", team_b: "الفريق الأبيض", unknown: "غير محسوم"};
  byId("vision-possession").textContent = control ? names[control.team] : "غير متاح";
  byId("vision-possession-totals").textContent = control
    ? ["team_a", "team_b", "unknown"].map(key => `${names[key]}: ${(control.frames[key] / fps).toFixed(1)} ث`).join(" · ")
    : "—";
  byId("vision-owner").textContent = control?.track_id ? `معرّف ${control.track_id}` : "—";
  const reasons = {
    controlled: "قرب مؤكد ومتكرر من قدم اللاعب",
    confirming: "بانتظار تأكيد الرصد عبر عدة فريمات",
    ball_missing: "لم يُرصد موقع موثوق للكرة",
    ball_invalid: "قياس الكرة غير صالح",
    players_missing: "لا يوجد كشف صالح للاعبين",
    ball_away_from_feet: "الكرة بعيدة عن القدم؛ قد تكون تمريرة أو كرة طائرة",
    contested: "أكثر من لاعب محتمل قرب الكرة",
    context_contested: "الكشف المكبّر رصد لاعبًا إضافيًا متداخلًا قرب الكرة",
    player_team_unknown: "هوية التتبع أو الفريق غير مؤكدة",
    mixed_shirts: "ألوان الفريقين متداخلة داخل صندوق اللاعب",
    team_conflict: "تصنيف القميص يتعارض مع الفريق المتتبّع",
    consecutive_ball_measurements_required: "بانتظار ثلاثة قياسات متتالية للكرة بعد انقطاع الرصد",
    current_owner_geometry_unresolved: "صندوق اللاعب الحالي غير صالح أو غير فريد",
    postgap_ball_separation: "ابتعدت الكرة عن قدم اللاعب بعد انقطاع الرصد؛ ننتظر تأكيدًا جديدًا للقرب"
  };
  const headFiltered = frame.ball === null && frame.ball_filter?.method === "anatomical_head026" &&
    frame.ball_filter?.reason === "persistent_anatomical_head_attachment_suspect";
  byId("vision-control-reason").textContent = headFiltered
    ? "استُبعد رصد غير موثوق قرب رأس لاعب"
    : control?.continuity_extension
      ? "استمرار سيطرة اللاعب السابق بدعم القياس الحالي وحركة الكرة واللاعب"
      : reasons[control?.reason] || "غير متاح في هذه النسخة";
  const counts = control?.frames;
  const known = counts ? counts.team_a + counts.team_b : 0;
  const all = counts ? known + counts.unknown : 0;
  byId("vision-control-coverage").textContent = all ? `${(100 * known / all).toFixed(1)}%` : "—";
  byId("vision-control-share").textContent = known >= 5 * fps && known / all >= .5
    ? `الداكن: ${(100 * counts.team_a / known).toFixed(1)}% · الأبيض: ${(100 * counts.team_b / known).toFixed(1)}%`
    : "لا توجد مدة محسومة كافية لعرض الحصص";
  byId("vision-seek").value = index / fps;
  const {observed, total, duration} = evidence(index);
  byId("vision-coverage").textContent =
    `${observed} من ${total} إطار · آخر ${duration.toFixed(1)} ثانية`;
  byId("vision-guidance").textContent = duration < 5
    ? "بانتظار خمس ثوانٍ من الفيديو لتقييم استمرارية الرصد."
    : observed / total < 0.8
      ? "رصد الكرة متقطّع في هذه الفترة. راجع المقطع قبل تقييم الاستحواذ أو التمريرات."
      : "رصد الكرة مستمر نسبيًا. راجع موقعها في الفيديو قبل الاعتماد عليه في التحليل.";
  position.textContent = `الإطار ${frame.source_frame} · ${(index / fps).toFixed(2)} ثانية من المقطع`;
}

function showError() {
  error.textContent = "تعذّر تشغيل الفيديو. تأكد من تجهيز حزمة الفيديو وتشغيل اللوحة المحلية.";
  error.hidden = false;
  position.textContent = "الفيديو غير متاح";
}

async function start() {
  try {
    const data = await fetch("/vision/data.json");
    if (!data.ok) throw new Error("Missing video timeline");
    const bundle = await data.json();
    if (bundle.source !== "processed_video_replay" || !bundle.frames.length ||
        !Number.isFinite(bundle.fps) || bundle.fps <= 0) throw new Error("Invalid timeline");
    loadQuality(bundle);

    video.addEventListener("loadedmetadata", () => {
      if (!Number.isFinite(video.duration) || Math.abs(video.duration - bundle.frames.length / bundle.fps) > 1 / bundle.fps) {
        showError();
        return;
      }
      evidence = trackingEvidence(bundle.frames, bundle.fps);
      timeline = bundle;
      byId("vision-control-method").textContent = bundle.control_profile?.name === "guarded"
        ? "نسخة تجريبية تتحقق من ابتعاد الكرة عن اللاعب بعد انقطاع الرصد؛ هندسة الصورة لا تثبت التلامس أو الاستحواذ الرسمي."
        : bundle.control_profile?.name === "temporal"
        ? "نسخة تجريبية لاستمرارية السيطرة؛ لا تنسب الكرة عند غياب قياسها الحالي، ولا تعدّ استحواذًا رسميًا."
        : bundle.possession_method === "causal_visible_foot_control"
        ? "التأكيد يعتمد على الرصد الحالي والسابق فقط، دون تعديل الفريمات السابقة."
        : "حزمة تحليل سابقة؛ لا تتوفر تفاصيل التأكيد في هذا الملف.";
      byId("vision-overlay-note").textContent = bundle.video_overlay?.method === "final_causal_visible_control_overlay"
        ? "الإطار الأخضر السميك يطابق قرار السيطرة النهائي على الإطار الحالي، ويختفي عندما لا يكون القرار محسومًا."
        : "هذا فيديو سابق؛ لا توجد فيه علامة موثقة مرتبطة بقرار السيطرة النهائي. راجع تفاصيل القرار بجانب الفيديو.";
      byId("vision-seek").max = (bundle.frames.length - 1) / bundle.fps;
      byId("vision-seek").step = 1 / bundle.fps;
      byId("vision-export").disabled = false;
      const requested = /^#f(\d+)$/.exec(window.location.hash);
      if (requested) {
        const selected = bundle.frames.findIndex(frame => frame.source_frame === Number(requested[1]));
        if (selected >= 0) video.currentTime = selected / bundle.fps;
      }
      renderAt(video.currentTime);
      if ("requestVideoFrameCallback" in video) {
        const renderFrame = (_, metadata) => {
          renderAt(metadata.mediaTime, true);
          video.requestVideoFrameCallback(renderFrame);
        };
        video.requestVideoFrameCallback(renderFrame);
      } else {
        video.addEventListener("timeupdate", () => renderAt(video.currentTime));
      }
    });
    for (const event of ["seeked", "ended"]) {
      video.addEventListener(event, () => renderAt(video.currentTime));
    }
    video.addEventListener("error", showError);
    video.src = "/vision/clip.webm";
  } catch {
    showError();
  }
}

byId("vision-seek").addEventListener("input", event => {
  video.currentTime = Number(event.target.value);
});
byId("vision-export").addEventListener("click", () => {
  if (!timeline || lastIndex < 0) return;
  const frames = timeline.frames.slice(0, lastIndex + 1);
  const report = {
    source: timeline.source, source_sha256: timeline.source_sha256 || null,
    fps: timeline.fps, through_source_frame: frames[frames.length - 1].source_frame,
    method: timeline.possession_method || "legacy_unverified_control", frames,
    video_overlay: timeline.video_overlay || null,
    control_profile: timeline.control_profile || null,
    limits: "Experimental visible control, not official possession. Unresolved frames excluded from team shares. No passes or tactical recommendations inferred."
  };
  const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url; link.download = "visible-control-review.json"; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

start();
