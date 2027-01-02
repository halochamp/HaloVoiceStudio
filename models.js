/* The "Models" window of the page: download, stop, delete and choose models. The same file is in HaloImageStudio, HaloVideoStudio and
   HaloVoiceStudio; the work is done by model_manager.py. It puts its own button into the page's header. */
(() => {
  // model_manager.py speaks English (the terminal uses it too); the page says the same in Thai. An unknown text is shown as it is.
  const THAI = [
    [/^(.+): the downloaded file is damaged/, n => n + ": ไฟล์ที่โหลดมาไม่สมบูรณ์ ลองใหม่ภายหลัง"],
    [/^(.+): Hugging Face refused the download \((\d+)\)/, (n, c) => n + ": Hugging Face ไม่ให้ดาวน์โหลด (" + c + ") ตรวจว่ากดยอมรับเงื่อนไขในหน้าโมเดลแล้ว และโทเคนเป็นของบัญชีเดียวกัน"],
    [/^(.+): the file is no longer at its source/, n => n + ": ไม่มีไฟล์นี้ที่ต้นทางแล้ว ใช้โปรแกรมรุ่นใหม่กว่านี้"],
    [/^The disk is full/, () => "พื้นที่ในเครื่องเต็ม เพิ่มพื้นที่ว่าง แล้วกดดาวน์โหลดอีกครั้ง จะโหลดต่อจากเดิม"],
    [/^(.+): no connection to (.+)/, (n, h) => n + ": ต่อ " + h + " ไม่ได้ ตรวจอินเทอร์เน็ต แล้วกดดาวน์โหลดอีกครั้ง จะโหลดต่อจากเดิม"],
    [/^a setup step failed: (.+)/, (n, hint) => "ติดตั้งชุดโปรแกรมไม่สำเร็จ (" + n + ") ดูสาเหตุท้ายไฟล์บันทึก แล้วกดดาวน์โหลดอีกครั้ง" + folder(hint)],
    [/^a setup step ended but its files are not there/, hint => "ติดตั้งจบแล้วแต่ไฟล์ไม่ครบ ดูสาเหตุในไฟล์บันทึก" + folder(hint)],
    [/^Not enough disk space: ([\d.]+) GB/, (n, hint) => "พื้นที่ไม่พอ ต้องโหลดอีก " + n + " GB" + (/Free is ([\d.]+)/.test(hint) ? " ว่างอยู่ " + RegExp.$1 + " GB" : "") + " ลบโมเดลที่ไม่ได้ใช้ก่อน"],
    [/^This model needs a Hugging Face token/, () => "โมเดลนี้ต้องใช้โทเคนของ Hugging Face จากบัญชีที่กดยอมรับเงื่อนไขแล้ว"],
    [/^That is not a Hugging Face token/, () => "โทเคนไม่ถูกต้อง โทเคนของ Hugging Face ขึ้นต้นด้วย hf_ และไม่มีช่องว่าง"],
    [/^The Trash did not take the files/, hint => "ย้ายไฟล์ไปถังขยะไม่ได้ ลบเองใน Finder" + folder(hint)],
    [/^The model is downloading/, () => "โมเดลนี้กำลังดาวน์โหลด กดหยุดก่อน"],
    [/^(.+) is not downloaded/, n => "ยังไม่ได้ดาวน์โหลด " + n],
    [/^The studio is working/, () => "โปรแกรมกำลังทำงานอยู่ รอให้งานเสร็จ แล้วค่อยลบโมเดล"],
  ];
  const folder = hint => { const f = /(\/.+?)(?:\. | says|$)/.exec(hint || ""); return f ? " · " + f[1] : ""; };
  const thai = (error, hint) => {
    for (const [pattern, say] of THAI) { const m = pattern.exec(error || ""); if (m) return say(...m.slice(1), hint || ""); }
    return [error, hint].filter(Boolean).join(" · ");
  };
  const css = `
  .hm-open { font:inherit; font-size:14.5px; font-weight:600; border:1px solid var(--accent); border-radius:10px; padding:6px 15px; background:#fff; color:var(--accent); cursor:pointer; white-space:nowrap; }
  .hm-open:hover { background:var(--accent); color:#fff; }
  dialog.hm { width:min(760px, calc(100vw - 32px)); max-height:86vh; border:0; border-radius:18px; padding:0; background:var(--bg); color:var(--ink); box-shadow:0 24px 64px rgba(30,27,75,.28); }
  dialog.hm::backdrop { background:rgba(30,27,75,.42); }
  .hm-top { position:sticky; top:0; z-index:1; display:flex; gap:12px; align-items:center; padding:14px 22px; background:#fff; border-bottom:1px solid var(--line); }
  .hm-top h2 { margin:0; font-size:19px; flex:1; }
  .hm-body { padding:14px 22px 22px; }
  .hm-quiet, .hm-note { color:var(--muted); font-size:14px; }
  .hm-note { margin:0 0 10px; }
  .hm-row { padding:14px 16px; margin-top:10px; border:1px solid var(--line); border-radius:14px; background:#fff; display:grid; grid-template-columns:minmax(0,1fr) auto; gap:8px 16px; align-items:center; }
  .hm-name { font-weight:600; font-size:17px; }
  .hm-tag { display:inline-block; font-size:13px; font-weight:600; border-radius:99px; padding:1px 10px; margin-left:8px; background:var(--accent-soft); color:var(--accent); }
  .hm-tag.hm-good { background:var(--ok-soft); color:var(--ok); }
  .hm-good { color:var(--ok); } .hm-bad { color:var(--bad); font-size:14.5px; }
  .hm-buttons { display:flex; gap:8px; flex-wrap:wrap; justify-content:flex-end; }
  .hm button.hm-b { font:inherit; font-size:14.5px; font-weight:600; border:1px solid #cbd5e1; border-radius:10px; padding:6px 14px; background:#fff; color:var(--ink); cursor:pointer; width:auto; }
  .hm button.hm-b:hover { border-color:var(--accent); }
  .hm button.hm-go { background:var(--accent); border-color:var(--accent); color:#fff; }
  .hm button.hm-del { border-color:transparent; background:none; color:var(--muted); font-weight:500; }
  .hm button.hm-del:hover { border-color:transparent; color:var(--bad); }
  .hm button.hm-sure { background:var(--bad); border-color:var(--bad); color:#fff; }
  .hm button:disabled { opacity:.5; cursor:default; }
  .hm-wide { grid-column:1 / -1; }
  .hm-bar { height:6px; border-radius:9px; background:#e0e7ff; overflow:hidden; margin:4px 0 6px; }
  .hm-bar i { display:block; height:100%; background:var(--accent); transition:width .6s; }
  .hm input.hm-token { width:100%; font:inherit; padding:9px 12px; border:1px solid #cbd5e1; border-radius:10px; margin:8px 0; background:#fff; color:var(--ink); }
  @media (max-width:560px) { .hm-row { grid-template-columns:minmax(0,1fr); } .hm-buttons { justify-content:flex-start; } .hm-body { padding:12px 14px 18px; } }`;
  const make = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids.filter(k => k !== null && k !== undefined)); return n; };
  document.head.append(make("style", {textContent: css}));

  let data = null, timer = null, speed = {}, ask = null, before = "", message = {};
  const list = make("div", {className: "hm-body"});
  const close = make("button", {type: "button", className: "hm-b", textContent: "ปิด", onclick: () => box.close()});
  const box = make("dialog", {className: "hm"}, make("div", {className: "hm-top"}, make("h2", {textContent: "โมเดล"}), close), list);
  box.addEventListener("close", () => { ask = null; clearTimeout(timer); timer = setTimeout(load, 5000); });
  box.addEventListener("click", e => { if (e.target === box) box.close(); });
  const opener = make("button", {type: "button", className: "hm-open", textContent: "โมเดล", onclick: () => { box.showModal(); load(); }});
  document.body.append(box);
  (document.querySelector("header") || document.body).append(opener);

  const busy = m => m.state === "queued" || m.state === "downloading";
  const size = gb => gb >= 10 ? Math.round(gb) + " GB" : gb >= 0.1 ? gb.toFixed(1) + " GB" : "น้อยกว่า 0.1 GB";

  async function load() {
    clearTimeout(timer);
    try {
      const next = await (await fetch("/api/models")).json();
      const now = Date.now();
      next.models.forEach(m => {      // speed from the last answers, for "time left"
        const s = speed[m.id];
        if (!busy(m)) { delete speed[m.id]; return; }
        const left = m.to_download_exact;
        if (!s) speed[m.id] = {at: now, left};
        else if (now - s.at > 8000) s.rate = (s.left - left) / ((now - s.at) / 1000);
      });
      data = next;
      if (load.first === undefined) { load.first = false; if (data.nothing_installed && !data.models.some(busy)) box.showModal(); }
      const state = data.models.map(m => m.id + m.state + m.in_use).join();
      if (before && state !== before) window.dispatchEvent(new Event("halo-models"));   // the page reads its status again
      before = state;
      draw();
    } catch { /* the server is starting or was stopped: asked again below */ }
    const wait = data && data.models.some(busy) ? (box.open ? 1500 : 5000) : box.open ? 4000 : 0;
    if (wait) timer = setTimeout(load, wait);
  }

  async function send(id, action, more = {}) {
    delete message[id];
    try {
      const answer = await (await fetch("/api/models", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({id, action, ...more})})).json();
      if (!answer.ok) message[id] = {bad: true, text: thai(answer.error, answer.hint)};
      else if (action === "delete") message[id] = {text: answer.trash ? "ย้ายไปถังขยะแล้ว ล้างถังขยะเพื่อให้ได้พื้นที่คืน " + size(answer.freed_gb) : "ไม่มีไฟล์ของโมเดลนี้โดยเฉพาะให้ลบ"};
    } catch { message[id] = {bad: true, text: "ติดต่อโปรแกรมไม่ได้ ลองเปิดโปรแกรมใหม่"}; }
    ask = null;
    load();
  }

  function timeLeft(m) {
    const s = speed[m.id];
    if (!s || !(s.rate > 1000)) return "";
    const sec = m.to_download_exact / s.rate;
    return " · เหลือประมาณ " + (sec > 5400 ? (sec / 3600).toFixed(1) + " ชั่วโมง" : sec > 90 ? Math.round(sec / 60) + " นาที" : "ไม่ถึง 2 นาที");
  }

  function row(m) {
    const button = (text, look, onclick, off = false) => make("button", {type: "button", className: "hm-b " + look, textContent: text, onclick, disabled: off});
    const name = make("div", {className: "hm-name"}, m.title);
    if (m.in_use) name.append(make("span", {className: "hm-tag hm-good", textContent: "ใช้อยู่"}));
    else if (m.state === "installed") name.append(make("span", {className: "hm-tag hm-good", textContent: "มีในเครื่องแล้ว"}));
    else if (m.recommended && !busy(m)) name.append(make("span", {className: "hm-tag", textContent: "แนะนำสำหรับเครื่องนี้"}));
    const facts = "ขนาด " + size(m.size_gb) + (m.ram_gib ? " · ใช้ RAM ประมาณ " + m.ram_gib + " GB" : "") + " · " + m.license;
    const info = make("div", {}, name, make("div", {textContent: m.about}), make("div", {className: "hm-quiet"}, facts, m.license_url ? " " : "",
      m.license_url ? make("a", {href: m.license_url, target: "_blank", rel: "noreferrer", textContent: "อ่านเงื่อนไข"}) : ""));
    const buttons = make("div", {className: "hm-buttons"});
    const line = make("div", {className: "hm-row"}, info, buttons);
    const wide = (...kids) => line.append(make("div", {className: "hm-wide"}, ...kids));
    const go = () => m.gated && !data.has_token || m.warning ? (ask = {id: m.id, what: "get"}, draw()) : send(m.id, "download");

    if (busy(m)) {
      buttons.append(button("หยุด", "", () => send(m.id, "cancel")));
      const bar = make("i"); bar.style.width = m.percent + "%";
      wide(make("div", {className: "hm-bar"}, bar), make("div", {className: "hm-quiet"},
        m.state === "queued" ? "รอให้โมเดลก่อนหน้าโหลดเสร็จ" : Math.floor(m.percent) + "% · " + (m.step || "กำลังเตรียม") + timeLeft(m)));
    } else {
      if (m.state !== "installed") buttons.append(button(m.state === "missing" ? "ดาวน์โหลด" : "โหลดต่อ", "hm-go", go));
      if (m.choice && m.state === "installed" && !m.in_use) buttons.append(button("ใช้ตัวนี้", "hm-go", () => send(m.id, "use")));
      if (m.can_delete) buttons.append(button(m.state === "installed" ? "ลบ" : "ลบไฟล์ที่ค้าง", "hm-del", () => { ask = {id: m.id, what: "delete"}; draw(); }));
      if (m.state === "error") wide(make("div", {className: "hm-bad", textContent: thai(m.error, m.hint)}));
      if (m.state === "stopped" || m.state === "cancelled") wide(make("div", {className: "hm-quiet", textContent: "หยุดไว้ที่ " + Math.floor(m.percent) + "% กดโหลดต่อเพื่อทำต่อจากเดิม"}));
      if (m.too_big && m.state !== "installed") wide(make("div", {className: "hm-quiet", textContent: "โมเดลนี้ใช้ RAM มากเมื่อเทียบกับเครื่องนี้ (" + Math.round(data.ram_gib) + " GB) อาจช้ามากหรือทำงานไม่จบ"}));
    }
    if (ask && ask.id === m.id && ask.what === "delete")
      wide(make("div", {textContent: "ลบ " + m.title + " ไหม ไฟล์จะไปอยู่ในถังขยะ และโหลดใหม่ได้ทุกเมื่อ"}),
        make("div", {className: "hm-buttons"}, button("ยกเลิก", "", () => { ask = null; draw(); }), button("ลบโมเดลนี้", "hm-sure", () => send(m.id, "delete"))));
    if (ask && ask.id === m.id && ask.what === "get") {
      const needs = m.gated && !data.has_token;
      const token = make("input", {className: "hm-token", type: "password", placeholder: "hf_...", autocomplete: "off"});
      token.setAttribute("aria-label", "โทเคน Hugging Face");
      wide(m.warning ? make("div", {textContent: m.warning}) : null,
        needs ? make("div", {}, "โมเดลนี้ต้องขอสิทธิ์ก่อน: กดยอมรับเงื่อนไขใน", make("a", {href: m.license_url, target: "_blank", rel: "noreferrer", textContent: "หน้าโมเดล"}), " แล้วสร้างโทเคนแบบ Read ใน",
          make("a", {href: "https://huggingface.co/settings/tokens", target: "_blank", rel: "noreferrer", textContent: "หน้าโทเคน"}), " มาวางที่นี่ โปรแกรมใช้ครั้งเดียวและไม่เก็บไว้") : null,
        needs ? token : null,
        make("div", {className: "hm-buttons"}, button("ยกเลิก", "", () => { ask = null; draw(); }),
          button(m.warning ? "เข้าใจแล้ว ดาวน์โหลด" : "ดาวน์โหลด", "hm-go", () => send(m.id, "download", needs ? {token: token.value.trim()} : {}))));
    }
    if (message[m.id]) wide(make("div", {className: message[m.id].bad ? "hm-bad" : "hm-quiet", textContent: message[m.id].text}));
    return line;
  }

  function draw() {
    if (!data) return;
    const loading = data.models.find(busy);
    opener.textContent = loading ? "โมเดล · " + Math.floor(loading.percent) + "%" : "โมเดล";
    if (!box.open || (document.activeElement && document.activeElement.classList.contains("hm-token"))) return;   // never wipe a token while it is typed
    const top = [make("p", {className: "hm-note", textContent: "โหลดเฉพาะตัวที่จะใช้ และลบตัวที่ไม่ใช้ได้ทุกเมื่อ · พื้นที่ว่าง " + Math.round(data.disk_free_gb) + " GB · RAM " + Math.round(data.ram_gib) + " GB"})];
    data.missing_tools.forEach(t => top.push(make("p", {className: "hm-note hm-bad"}, "ยังไม่มีโปรแกรม " + t.name + " (" + t.why + ") เปิด Terminal แล้วพิมพ์: ", make("code", {textContent: t.how}))));
    list.replaceChildren(...top, ...data.models.map(row));
  }
  load();
})();
