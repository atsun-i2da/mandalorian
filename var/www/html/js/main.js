// ================================================================
// main.js  –  Photo Booth メインロジック  v7
//
// モード遷移:
//   STANDBY → [ポーズ検出] → EVENT → [リセット] → STANDBY
//
// セグメンテーション: MODNet (Transformers.js + ONNX Runtime WebGPU)
//   - 待機中: 512×512 に縮小して推論（速度優先）
//   - 撮影時: 1920×1088 にパディングして推論（品質優先）
//
// 依存:
//   epos-2.27.0.js, popmotion-11.0.5.js, common_utils.js, config.js
// ================================================================

import { PoseLandmarker, HandLandmarker, FilesetResolver }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

// Transformers.js (MODNet)
import { AutoModel, AutoProcessor, RawImage, env }
  from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3/dist/transformers.min.js";

// ================================================================
// 定数
// ================================================================
const MODE_STANDBY = 'STANDBY';
const MODE_EVENT   = 'EVENT';

// MODNet推論解像度（32の倍数）
const MODNET_W = 512;  // 待機中
const MODNET_H = 512;

// 撮影時解像度（1080をパディング→1088）
const CAP_W = 1920;
const CAP_H = 1088; // 1080 + 8パディング

// ================================================================
// DOM参照
// ================================================================
let canvasMain, ctx, logoImg;
let alertOverlay, alertText, alertOk, flashOverlay;
let settingsPanel, btnSettings, valFps, valFpsComposite;

// ================================================================
// ポーズ判定パラメータ
// ================================================================
const POSE_PARAMS = {
    minFrames   : 5,
    zThresh     : 0.25,
    yMargin     : 0.05,
    elbowMin    : 120,
    visThresh   : 0.5,
    fingerThresh: 0.09,
    fingerUpThr : -0.08,
};

// ================================================================
// 状態変数
// ================================================================
let mode           = MODE_STANDBY;
let poseLandmarker = null;
let handLandmarker = null;
let modnetModel    = null;
let modnetProc     = null;
let modnetReady    = false;
let videoEl        = null;
let videoStream    = null;
let videoTrack     = null;
let lastVideoTime  = -1;
let needsRotate    = true;
let lastHandResult = null;
let frameCount     = 0;
let contFrames     = 0;
let triggered      = false;
let fpsCounter     = 0;
let fpsTime        = performance.now();

let bgKey          = 'a';
let setupDone      = false;
let segReady       = false;
let useHand        = true;
let altMode        = false;
let skeletonShow   = false;
let temporalAlpha  = 0.3;   // MODNetは精度高いので少し平滑化
let edgeBlurEnable = true;
let edgeBlur       = 2;
let edgeErode      = 0.003;
let debugMask      = false;

var url_host        = window.location.protocol + '//' + window.location.host;
var printer_ip_addr = null;

// 背景画像
const bgImages = {};

// ================================================================
// MODNet推論関連
// ================================================================
// 推論用canvas（待機中 512×512）
var inferCv = null, inferCtx = null;
// パディング用canvas（待機中）
var padCv = null, padCtx = null;

// 推論ループ制御
let segRunning    = false;  // 推論中フラグ（重複防止）
let latestMask    = null;   // 最新マスク（Float32Array）
let latestMaskW   = 0;
let latestMaskH   = 0;

// ================================================================
// WebGL
// ================================================================
var gl = null, glCv = null, rotCamCv = null, rotCamCtx = null;
var prog = null, uLoc = {};
var texCam = null, texSeg = null, texBg = null, texPrevSeg = null;
var glOW = 0, glOH = 0;
var segBuf = null;
var _lastBgKeyGL = null;

// ================================================================
// 初期化
// ================================================================
function init() {
    canvasMain      = document.getElementById('canvas-main');
    ctx             = canvasMain.getContext('2d');
    logoImg         = document.getElementById('logo-img');
    alertOverlay    = document.getElementById('alert-overlay');
    alertText       = document.getElementById('alert-text');
    alertOk         = document.getElementById('alert-ok');
    flashOverlay    = document.getElementById('flash-overlay');
    settingsPanel   = document.getElementById('settings-panel');
    btnSettings     = document.getElementById('btn-settings');
    valFps          = document.getElementById('val-fps');
    valFpsComposite = document.getElementById('val-fps-composite');

    // 推論用canvas
    inferCv        = document.createElement('canvas');
    inferCv.width  = MODNET_W;
    inferCv.height = MODNET_H;
    inferCtx       = inferCv.getContext('2d');

    // パディング用canvas（待機中: 1280×736 相当を512×512に）
    padCv          = document.createElement('canvas');
    padCv.width    = MODNET_W;
    padCv.height   = MODNET_H;
    padCtx         = padCv.getContext('2d');

    if (conf.setting_button === 'hidden') {
        btnSettings.classList.add('hidden-btn');
    } else {
        btnSettings.classList.remove('hidden-btn');
    }

    setupUI();
    setupInitDialogs();
    initGL();
    loadModels();
    loadBgImages();
}

// ================================================================
// 初期設定ダイアログ
// ================================================================
function setupInitDialogs() {
    navigator.mediaDevices.enumerateDevices().then(function(devices) {
        var cams = devices.filter(function(d) { return d.kind === 'videoinput'; });
        var sel  = document.getElementById('setup-cam-select');
        sel.innerHTML = '';
        if (cams.length === 0) { sel.innerHTML = '<option>カメラが見つかりません</option>'; return; }
        cams.forEach(function(cam, i) {
            var opt = document.createElement('option');
            opt.value = cam.deviceId;
            opt.textContent = cam.label || ('Camera ' + (i + 1));
            sel.appendChild(opt);
        });
    }).catch(function() {});

    var dlg1        = document.getElementById('setup-dialog-1');
    var dlg2        = document.getElementById('setup-dialog-2');
    var dlg3        = document.getElementById('setup-dialog-3');
    var selCam      = document.getElementById('setup-cam-select');
    var btnCamStart = document.getElementById('setup-cam-start');
    var btnOk1      = document.getElementById('setup-1-ok');
    var statusEl    = document.getElementById('setup-cam-status');

    btnCamStart.addEventListener('click', async function() {
        if (videoStream && videoStream.active) return;
        btnCamStart.disabled = true;
        statusEl.textContent = '起動中...';
        statusEl.className   = 'setup-status';
        try {
            // 待機中は1280×720で起動
            videoStream = await navigator.mediaDevices.getUserMedia({
                video: { deviceId: { ideal: selCam.value }, width: { ideal: 1280 }, height: { ideal: 720 } }
            });
            videoTrack = videoStream.getVideoTracks()[0];
            var actualDeviceId = videoTrack.getSettings().deviceId;
            var devices = await navigator.mediaDevices.enumerateDevices();
            var cams    = devices.filter(function(d) { return d.kind === 'videoinput'; });
            [selCam, document.getElementById('cam-select')].forEach(function(sel) {
                sel.innerHTML = '';
                cams.forEach(function(cam, i) {
                    var opt = document.createElement('option');
                    opt.value = cam.deviceId;
                    opt.textContent = cam.label || ('Camera ' + (i + 1));
                    if (cam.deviceId === actualDeviceId) opt.selected = true;
                    sel.appendChild(opt);
                });
            });
            if (!videoEl) {
                videoEl = document.createElement('video');
                videoEl.autoplay = true;
                videoEl.playsInline = true;
            }
            videoEl.srcObject = videoStream;
            await new Promise(function(r) { videoEl.onloadedmetadata = r; });
            needsRotate       = videoEl.videoWidth > videoEl.videoHeight;
            canvasMain.width  = needsRotate ? videoEl.videoHeight : videoEl.videoWidth;
            canvasMain.height = needsRotate ? videoEl.videoWidth  : videoEl.videoHeight;
            console.log('camera:', videoEl.videoWidth + 'x' + videoEl.videoHeight);
            statusEl.className   = 'setup-status ok';
            statusEl.textContent = 'MODNet準備中...';
            btnOk1.disabled      = true;
            updateCamButton();
            setStatus('モデル読み込み中...');
            requestAnimationFrame(detect);
            startSegLoop(); // 推論ループ開始
        } catch(e) {
            videoStream = null;
            statusEl.textContent = e.name === 'OverconstrainedError'
                ? 'このカメラは使用できません。'
                : 'エラー: ' + e.name + ' / ' + e.message;
            statusEl.className   = 'setup-status err';
            btnCamStart.disabled = false;
        }
    });

    btnOk1.addEventListener('click', function() {
        dlg1.style.display = 'none';
        dlg2.style.display = 'flex';
    });

    var setupBgSel = document.getElementById('setup-bg-select');
    if (setupBgSel) {
        setupBgSel.addEventListener('change', function() {
            bgKey = this.value;
            var bgMain = document.getElementById('bg-select');
            if (bgMain) bgMain.value = this.value;
        });
    }
    document.getElementById('setup-2-ok').addEventListener('click', function() {
        if (setupBgSel) bgKey = setupBgSel.value;
        dlg2.style.display = 'none';
        dlg3.style.display = 'flex';
    });

    function parseIP(ids) {
        var octs = ids.map(function(id) { return parseInt(document.getElementById(id).value, 10); });
        if (octs.some(function(v) { return isNaN(v) || v < 0 || v > 255; })) return null;
        return octs.join('.');
    }
    document.getElementById('setup-3-ok').addEventListener('click', function() {
        var ip = parseIP(['setup-ip-1','setup-ip-2','setup-ip-3','setup-ip-4']);
        var errEl = document.getElementById('setup-ip-error');
        if (!ip) { errEl.style.visibility = 'visible'; return; }
        errEl.style.visibility = 'hidden';
        printer_ip_addr = ip;
        _setupDone();
    });
    document.getElementById('setup-3-skip').addEventListener('click', function() {
        document.getElementById('setup-ip-error').style.visibility = 'hidden';
        printer_ip_addr = null;
        _setupDone();
    });
    function _setupDone() {
        dlg3.style.display   = 'none';
        btnSettings.disabled = false;
        setupDone            = true;
        syncDevIP();
    }
}

// ================================================================
// UI セットアップ
// ================================================================
function syncDevIP() {
    if (!printer_ip_addr) return;
    var octs = printer_ip_addr.split('.');
    ['dev-ip-1','dev-ip-2','dev-ip-3','dev-ip-4'].forEach(function(id, i) {
        var el = document.getElementById(id);
        if (el) el.value = octs[i] || '';
    });
}

function setupUI() {
    document.querySelectorAll('.sp-tab').forEach(function(tab) {
        tab.addEventListener('click', function() {
            document.querySelectorAll('.sp-tab').forEach(function(t) { t.classList.remove('active'); });
            document.querySelectorAll('.sp-tabpane').forEach(function(p) { p.style.display = 'none'; });
            tab.classList.add('active');
            document.getElementById('tab-' + tab.dataset.tab).style.display = '';
        });
    });

    var devPrintEnable = document.getElementById('dev-print-enable');
    if (devPrintEnable) {
        devPrintEnable.checked = true;
        devPrintEnable.addEventListener('change', function() { conf.qrcode_print = this.checked; });
    }

    function parseDevIP() {
        var octs = ['dev-ip-1','dev-ip-2','dev-ip-3','dev-ip-4'].map(function(id) {
            return parseInt(document.getElementById(id).value, 10);
        });
        if (octs.some(function(v) { return isNaN(v) || v < 0 || v > 255; })) return null;
        return octs.join('.');
    }
    ['dev-ip-1','dev-ip-2','dev-ip-3','dev-ip-4'].forEach(function(id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('change', function() {
            var ip = parseDevIP();
            var errEl = document.getElementById('dev-ip-error');
            if (!ip) { if (errEl) errEl.style.display = 'block'; }
            else { if (errEl) errEl.style.display = 'none'; printer_ip_addr = ip; }
        });
    });

    btnSettings.addEventListener('click', function(e) {
        e.stopPropagation();
        settingsPanel.classList.add('open');
    });
    document.addEventListener('click', function(e) {
        if (settingsPanel.classList.contains('open') && !settingsPanel.contains(e.target)) {
            settingsPanel.classList.remove('open');
        }
    });
    alertOk.addEventListener('click', function() { alertOverlay.classList.remove('visible'); });

    // カメラ設定
    document.getElementById('cam-start').addEventListener('click', startCamera);
    bindSlider('min-frames',       function(v) { POSE_PARAMS.minFrames    = v; });
    bindSlider('z-thresh',         function(v) { POSE_PARAMS.zThresh      = v; });
    bindSlider('y-margin',         function(v) { POSE_PARAMS.yMargin      = v; });
    bindSlider('elbow-angle',      function(v) { POSE_PARAMS.elbowMin     = v; });
    bindSlider('finger-thresh',    function(v) { POSE_PARAMS.fingerThresh = v; });
    bindSlider('finger-up-thresh', function(v) { POSE_PARAMS.fingerUpThr  = v; });

    document.getElementById('use-hand').addEventListener('change', function() {
        useHand = this.checked;
        ['row-alternate','row-finger-thresh','row-finger-up','cond-hand','cond-finger-up'].forEach(function(id) {
            var el = document.getElementById(id);
            if (el) el.classList.toggle('grayout', !useHand);
        });
    });
    document.getElementById('alternate-mode').addEventListener('change', function() { altMode = this.checked; });
    document.getElementById('skeleton-show').addEventListener('change', function() { skeletonShow = this.checked; });

    // 合成設定
    var tSlider = document.getElementById('temporal-alpha');
    if (tSlider) {
        tSlider.addEventListener('input', function() {
            temporalAlpha = parseFloat(this.value);
            var vEl = document.getElementById('v-temporal');
            if (vEl) vEl.textContent = this.value;
        });
    }
    var tEdge = document.getElementById('t-edge');
    if (tEdge) tEdge.addEventListener('change', function() { edgeBlurEnable = this.checked; });
    bindSlider('e-blur',  function(v) { edgeBlur  = v; });
    bindSlider('e-erode', function(v) { edgeErode = v; });

    var bgSel = document.getElementById('bg-select');
    if (bgSel) bgSel.addEventListener('change', function() { bgKey = this.value; });
    var tDbg = document.getElementById('t-dbg');
    if (tDbg) tDbg.addEventListener('change', function() { debugMask = this.checked; });

    // 初期grayout
    ['row-alternate','row-finger-thresh','row-finger-up','cond-hand','cond-finger-up'].forEach(function(id) {
        var el = document.getElementById(id);
        if (el) el.classList.toggle('grayout', !useHand);
    });
}

function bindSlider(id, cb) {
    var el    = document.getElementById(id);
    var valEl = document.getElementById(id + '-val');
    if (!el) return;
    el.addEventListener('input', function() {
        var v = parseFloat(this.value);
        if (valEl) valEl.textContent = v;
        cb(v);
    });
}

// ================================================================
// カメラ
// ================================================================
function updateCamButton() {
    var btn = document.getElementById('cam-start');
    if (!btn) return;
    if (videoStream && videoStream.active) {
        btn.textContent = 'カメラ停止'; btn.classList.add('danger');
    } else {
        btn.textContent = 'カメラ開始'; btn.classList.remove('danger');
    }
}
function stopCamera() {
    if (videoStream) { videoStream.getTracks().forEach(function(t) { t.stop(); }); videoStream = null; }
    if (videoEl) videoEl.srcObject = null;
    videoTrack = null;
    setStatus('カメラ停止中');
    updateCamButton();
}
async function startCamera() {
    if (videoStream && videoStream.active) { stopCamera(); return; }
    var sel = document.getElementById('cam-select');
    try {
        videoStream = await navigator.mediaDevices.getUserMedia({
            video: { deviceId: { ideal: sel.value }, width: { ideal: 1280 }, height: { ideal: 720 } }
        });
        videoTrack = videoStream.getVideoTracks()[0];
        var deviceId = videoTrack.getSettings().deviceId;
        var devices  = await navigator.mediaDevices.enumerateDevices();
        var cams     = devices.filter(function(d) { return d.kind === 'videoinput'; });
        sel.innerHTML = '';
        cams.forEach(function(cam, i) {
            var opt = document.createElement('option');
            opt.value = cam.deviceId;
            opt.textContent = cam.label || ('Camera ' + (i + 1));
            if (cam.deviceId === deviceId) opt.selected = true;
            sel.appendChild(opt);
        });
        if (!videoEl) {
            videoEl = document.createElement('video');
            videoEl.autoplay = true;
            videoEl.playsInline = true;
        }
        videoEl.srcObject = videoStream;
        await new Promise(function(r) { videoEl.onloadedmetadata = r; });
        needsRotate       = videoEl.videoWidth > videoEl.videoHeight;
        canvasMain.width  = needsRotate ? videoEl.videoHeight : videoEl.videoWidth;
        canvasMain.height = needsRotate ? videoEl.videoWidth  : videoEl.videoHeight;
        setStatus('検出中...');
        updateCamButton();
        requestAnimationFrame(detect);
        startSegLoop();
    } catch(e) {
        setStatus('カメラエラー: ' + e.name + ' / ' + e.message, true);
        updateCamButton();
    }
}

// ================================================================
// モデルロード（MediaPipe Pose/Hand + MODNet）
// ================================================================
async function loadModels() {
    setStatus('モデル読み込み中...');
    try {
        var vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
        );
        poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
                delegate: "GPU"
            },
            runningMode: "VIDEO", numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence : 0.5,
            minTrackingConfidence     : 0.5,
        });
        handLandmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
                delegate: "GPU"
            },
            runningMode: "VIDEO", numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence : 0.5,
            minTrackingConfidence     : 0.5,
        });

        // MODNet ロード（ローカルモデル優先）
        setStatus('MODNet読み込み中...');
        env.allowLocalModels  = true;
        env.allowRemoteModels = false; // モデルファイルはローカルのみ
        env.localModelPath    = '/model/';
        // WASMランタイム（ort-wasm-simd-threaded.wasm等）はCDNから取得
        // ※allowRemoteModelsはモデルファイルの制御のみ、WASMランタイムは別
        env.backends.onnx.wasm.numThreads = 1;
        // WASMランタイムのパスを明示指定（CDN）
        env.backends.onnx.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';

        modnetProc = await AutoProcessor.from_pretrained('modnet', {
            local_files_only: true,
        });

        // wasm + model_quantized で確実にロード
        // （WebGPUはWindowsで動作不安定なため無効化）
        setStatus('MODNet (CPU) 読み込み中...');
        modnetModel = await AutoModel.from_pretrained('modnet', {
            dtype           : 'fp32',
            device          : 'wasm',
            model_file_name : 'model_quantized',
            local_files_only: true,
        });
        console.log('MODNet loaded: wasm + model_quantized.onnx');

        modnetReady = true;
        setStatus('');
        console.log('MODNet ready');

        // ダイアログ1のOKボタンを有効化
        var okBtn1 = document.getElementById('setup-1-ok');
        if (okBtn1) okBtn1.disabled = false;
        var statusDlg = document.getElementById('setup-cam-status');
        if (statusDlg && videoEl) statusDlg.textContent = '準備完了';

    } catch(e) {
        setStatus('モデル読み込み失敗: ' + e.message, true);
        console.error(e);
    }
}

// ================================================================
// 背景画像ロード
// ================================================================
function loadBgImages() {
    ['a','b','c','d'].forEach(function(key) {
        var img = new Image();
        img.src = 'img/background-' + key + '.jpg';
        img.onload = function() { bgImages[key] = img; };
    });
}

// ================================================================
// MODNet推論ループ（非同期・独立）
// requestAnimationFrameとは別に走り、常に最新マスクを更新する
// ================================================================
async function startSegLoop() {
    while (true) {
        // videoが準備できて、MODNetがロード済みで、推論中でなければ実行
        if (modnetReady && videoEl && videoEl.readyState >= 2 && !segRunning && mode !== MODE_EVENT) {
            segRunning = true;
            try {
                await runModNet();
            } catch(e) {
                console.warn('MODNet error:', e);
            }
            segRunning = false;
        }
        // 少し待つ（推論が速すぎてメインスレッドを圧迫しないよう）
        await new Promise(function(r) { setTimeout(r, 0); });
    }
}

// MODNet推論本体（待機中 512×512）
async function runModNet() {
    if (!videoEl || videoEl.readyState < 2) return;

    // 1. videoを 512×512 の padCv に描画
    //    回転なしでそのまま描画（MODNetは横長入力で推論）
    //    マスクのUV変換はシェーダー側で対応
    var vw = videoEl.videoWidth;
    var vh = videoEl.videoHeight;

    padCtx.fillStyle = '#000';
    padCtx.fillRect(0, 0, MODNET_W, MODNET_H);

    // videoElをそのまま（回転なし）letterboxリサイズ
    var scale = Math.min(MODNET_W / vw, MODNET_H / vh);
    var dw = vw * scale;
    var dh = vh * scale;
    var dx = (MODNET_W - dw) / 2;
    var dy = (MODNET_H - dh) / 2;
    padCtx.drawImage(videoEl, dx, dy, dw, dh);

    // 2. RawImage に変換して MODNet に渡す
    var rawImg = await RawImage.fromCanvas(padCv);
    var processed = await modnetProc(rawImg);

    // MODNetの入力名は 'input'（pixel_valuesをinputにリマップ）
    var inputs = { input: processed.pixel_values };

    var output = await modnetModel(inputs);

    // 3. マスクを取得（Float32Array, 0〜1）
    // 出力キーはモデルによって異なるため両方試みる
    var outTensor = output.output || output.sigmoid || output[Object.keys(output)[0]];
    var maskData = outTensor.data;
    var w = outTensor.dims[outTensor.dims.length - 1];
    var h = outTensor.dims[outTensor.dims.length - 2];

    // 4. letterbox の有効領域だけをトリムして元の縦横比に戻す
    //    ここでは簡単に全体をそのまま latestMask に保存し
    //    WebGL側でUV調整する（dx/dy/dw/dhをuniformで渡す）
    latestMask  = maskData;
    latestMaskW = w;
    latestMaskH = h;

    // letterbox情報をグローバルに保存（WebGLシェーダーで使用）
    segLetterboxDx = dx / MODNET_W;
    segLetterboxDy = dy / MODNET_H;
    segLetterboxDw = dw / MODNET_W;
    segLetterboxDh = dh / MODNET_H;

    // 5. マスクをUint8Arrayに変換してWebGLテクスチャにアップロード
    if (!segBuf || segBuf.length !== w * h) segBuf = new Uint8Array(w * h);
    for (var i = 0; i < w * h; i++) {
        segBuf[i] = (maskData[i] * 255) | 0;
    }
    uploadSegTex(w, h);

    // セグ準備完了
    if (!segReady) {
        segReady = true;
        var statusDlg = document.getElementById('setup-cam-status');
        var okBtn1    = document.getElementById('setup-1-ok');
        if (statusDlg) statusDlg.textContent = '準備完了';
        if (okBtn1)    okBtn1.disabled = false;
    }
}

// letterbox UV情報（グローバル）
var segLetterboxDx = 0, segLetterboxDy = 0, segLetterboxDw = 1, segLetterboxDh = 1;

// 撮影時の高解像度MODNet処理
async function runModNetHiRes(canvas) {
    if (!modnetReady) return null;
    try {
        var rawImg = await RawImage.fromCanvas(canvas);
        var processed = await modnetProc(rawImg);
        var inputs = { input: processed.pixel_values };
        var output = await modnetModel(inputs);
        var outTensor = output.output || output.sigmoid || output[Object.keys(output)[0]];
        return outTensor;
    } catch(e) {
        console.error('MODNet hi-res error:', e);
        return null;
    }
}

// ================================================================
// メイン描画ループ（requestAnimationFrame）
// 推論はstartSegLoopが独立して実行、ここは描画のみ
// ================================================================
function detect() {
    requestAnimationFrame(detect);

    fpsCounter++;
    var now = performance.now();
    if (now - fpsTime >= 1000) {
        var fps = Math.round(fpsCounter * 1000 / (now - fpsTime));
        if (valFps) valFps.textContent = fps;
        if (valFpsComposite) valFpsComposite.textContent = fps;
        fpsCounter = 0;
        fpsTime    = now;
    }

    if (mode === MODE_EVENT) return;
    if (!poseLandmarker || !videoEl || videoEl.readyState < 2) return;
    if (videoEl.currentTime === lastVideoTime) return;
    lastVideoTime = videoEl.currentTime;
    frameCount++;

    var vw = videoEl.videoWidth;
    var vh = videoEl.videoHeight;

    // WebGL合成描画（最新マスクをそのまま使う）
    var composited = buildComposited(vw, vh);
    if (composited) ctx.drawImage(composited, 0, 0);

    // ポーズ検出
    var runPose    = !(altMode && useHand) || (frameCount % 2 === 1);
    var poseResult = runPose ? poseLandmarker.detectForVideo(videoEl, now) : { landmarks: null };

    if (handLandmarker && (!(altMode && useHand) || (frameCount % 2 === 0))) {
        lastHandResult = handLandmarker.detectForVideo(videoEl, now + 1);
    }

    if (skeletonShow && poseResult.landmarks && poseResult.landmarks.length > 0) {
        drawSkeleton(poseResult.landmarks[0]);
    }

    if (setupDone && mode === MODE_STANDBY && poseResult.landmarks && poseResult.landmarks.length > 0) {
        checkPoseTrigger(poseResult.landmarks[0]);
    } else if (mode === MODE_STANDBY) {
        contFrames = 0; triggered = false;
        updateCondUI(null); updateFrameBar(); updatePoseStatus(false);
    }
}

// ================================================================
// WebGL シェーダー（MODNet用・シンプル化）
// ================================================================
var VS = `
attribute vec2 a_pos;
varying   vec2 v_uv;
void main(){
  v_uv=vec2(a_pos.x*.5+.5,a_pos.y*.5+.5);
  gl_Position=vec4(a_pos,0.,1.);
}`;

var FS = `
precision mediump float;
varying vec2 v_uv;
uniform sampler2D u_cam;
uniform sampler2D u_seg;
uniform sampler2D u_bg;
uniform sampler2D u_prevSeg;
uniform float u_erode;
uniform float u_blurSt;
uniform float u_temporal;
uniform int   u_useSeg;
uniform int   u_debug;
uniform int   u_needsRotate;
// letterbox UV変換パラメータ
uniform float u_lbX, u_lbY, u_lbW, u_lbH;

vec2 segUV(vec2 uv){
  // rotCamCv（回転済み）のUVを元ビデオ（横長）のUVに逆変換してからletterbox変換
  // needsRotate=true: 反時計90度回転済み → 元に戻す（時計回り90度）
  vec2 rawUv = u_needsRotate==1 ? vec2(1.0-uv.y, uv.x) : uv;
  // letterbox内のUVに変換
  vec2 s = (rawUv - vec2(u_lbX, u_lbY)) / vec2(u_lbW, u_lbH);
  return clamp(s, 0.0, 1.0);
}

float segAlpha(vec2 suv){
  return texture2D(u_seg, suv).r;
}

float blurSeg(vec2 suv, float st){
  float s=0.;
  for(int dx=-2;dx<=2;dx++)
    for(int dy=-2;dy<=2;dy++)
      s+=segAlpha(suv+vec2(float(dx),float(dy))*st);
  return s/25.;
}

void main(){
  vec2 uv  = v_uv;
  vec2 uvE = u_erode>0. ? uv+normalize(uv-vec2(.5))*u_erode : uv;
  vec2 suv = segUV(uvE);
  float bs = u_blurSt;

  float sgA = (u_useSeg==1)
    ? (bs>0. ? blurSeg(suv,bs) : segAlpha(suv))
    : 1.0;

  // Temporal smoothing
  float prevA = texture2D(u_prevSeg, suv).r;
  float fa = mix(sgA, prevA, u_temporal);

  if(u_debug==1){ gl_FragColor=vec4(vec3(fa),1.); return; }
  vec3 cam = texture2D(u_cam, uv).rgb;
  vec3 bg  = texture2D(u_bg,  uv).rgb;
  gl_FragColor = vec4(mix(bg, cam, fa), 1.);
}`;

function initGL() {
    glCv      = document.getElementById('canvas-gl');
    rotCamCv  = document.getElementById('canvas-rotcam');
    rotCamCtx = rotCamCv.getContext('2d');
    gl = glCv.getContext('webgl', {alpha:false, antialias:false, powerPreference:'high-performance'});
    if (!gl) { console.error('WebGL not available'); return false; }

    var sh = function(t, src) {
        var s = gl.createShader(t);
        gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s));
        return s;
    };
    prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) { console.error(gl.getProgramInfoLog(prog)); return false; }
    gl.useProgram(prog);

    var buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1,1,-1,-1,1,1,1]), gl.STATIC_DRAW);
    var al = gl.getAttribLocation(prog, 'a_pos');
    gl.enableVertexAttribArray(al);
    gl.vertexAttribPointer(al, 2, gl.FLOAT, false, 0, 0);

    ['u_cam','u_seg','u_bg','u_prevSeg',
     'u_erode','u_blurSt','u_temporal',
     'u_useSeg','u_debug','u_needsRotate',
     'u_lbX','u_lbY','u_lbW','u_lbH'
    ].forEach(function(n) { uLoc[n] = gl.getUniformLocation(prog, n); });

    var mkTex = function(unit, filter) {
        filter = filter || gl.LINEAR;
        gl.activeTexture(gl.TEXTURE0 + unit);
        var t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
        return t;
    };
    texCam     = mkTex(0);
    texSeg     = mkTex(1, gl.LINEAR);
    texBg      = mkTex(2);
    texPrevSeg = mkTex(3, gl.LINEAR);

    gl.uniform1i(uLoc['u_cam'],     0);
    gl.uniform1i(uLoc['u_seg'],     1);
    gl.uniform1i(uLoc['u_bg'],      2);
    gl.uniform1i(uLoc['u_prevSeg'], 3);

    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texBg);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, 1, 1, 0, gl.RGB, gl.UNSIGNED_BYTE, new Uint8Array([20,20,40]));
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, texPrevSeg);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, 1, 1, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, new Uint8Array([0]));

    console.log('WebGL initialized (MODNet mode)');
    return true;
}

function uploadCamTex(src) {
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texCam);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
}
function uploadBgTex(src) {
    gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, texBg);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, src);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    _lastBgKeyGL = bgKey;
}
function uploadSegTex(w, h) {
    if (!segBuf || !gl) return;
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, texSeg);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, w, h, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, segBuf);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    // 同データを prevSeg にも保存
    gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, texPrevSeg);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.LUMINANCE, w, h, 0, gl.LUMINANCE, gl.UNSIGNED_BYTE, segBuf);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
}

function setGLUniforms(ow) {
    gl.uniform1f(uLoc['u_erode'],    edgeBlurEnable ? edgeErode : 0);
    gl.uniform1f(uLoc['u_blurSt'],   (edgeBlurEnable && edgeBlur > 0 && ow > 0) ? edgeBlur / ow : 0);
    gl.uniform1f(uLoc['u_temporal'], temporalAlpha);
    gl.uniform1i(uLoc['u_useSeg'],   segReady ? 1 : 0);
    gl.uniform1i(uLoc['u_debug'],    debugMask ? 1 : 0);
    gl.uniform1i(uLoc['u_needsRotate'], needsRotate ? 1 : 0);
    // letterbox UV
    gl.uniform1f(uLoc['u_lbX'], segLetterboxDx);
    gl.uniform1f(uLoc['u_lbY'], segLetterboxDy);
    gl.uniform1f(uLoc['u_lbW'], segLetterboxDw);
    gl.uniform1f(uLoc['u_lbH'], segLetterboxDh);
}

function buildComposited(vw, vh) {
    if (!gl) return null;
    var ow = needsRotate ? vh : vw;
    var oh = needsRotate ? vw : vh;
    if (ow !== glOW || oh !== glOH) {
        glOW = ow; glOH = oh;
        glCv.width = ow; glCv.height = oh;
        rotCamCv.width = ow; rotCamCv.height = oh;
        gl.viewport(0, 0, ow, oh);
        segBuf = null;
    }
    var bgImg = bgImages[bgKey];
    if (bgImg && bgKey !== _lastBgKeyGL) uploadBgTex(bgImg);

    if (needsRotate) {
        rotCamCtx.save();
        rotCamCtx.translate(0, oh);
        rotCamCtx.rotate(-Math.PI / 2);
        rotCamCtx.drawImage(videoEl, 0, 0, vw, vh);
        rotCamCtx.restore();
    } else {
        rotCamCtx.drawImage(videoEl, 0, 0, vw, vh);
    }
    uploadCamTex(rotCamCv);
    setGLUniforms(ow);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    return glCv;
}

// ================================================================
// スケルトン描画
// ================================================================
function lmToCanvas(p) {
    return needsRotate
        ? { x: p.y * canvasMain.width, y: (1 - p.x) * canvasMain.height }
        : { x: p.x * canvasMain.width, y: p.y * canvasMain.height };
}
function drawSkeleton(lm) {
    ctx.strokeStyle = '#00FF88'; ctx.lineWidth = 3;
    for (var conn of PoseLandmarker.POSE_CONNECTIONS) {
        var i = conn.start !== undefined ? conn.start : conn[0];
        var j = conn.end   !== undefined ? conn.end   : conn[1];
        var a = lm[i], b = lm[j];
        if (!a || !b) continue;
        var ca = lmToCanvas(a), cb = lmToCanvas(b);
        ctx.beginPath(); ctx.moveTo(ca.x, ca.y); ctx.lineTo(cb.x, cb.y); ctx.stroke();
    }
    for (var p of lm) {
        var c = lmToCanvas(p);
        ctx.fillStyle = '#FF4444';
        ctx.beginPath(); ctx.arc(c.x, c.y, 5, 0, Math.PI * 2); ctx.fill();
    }
}

// ================================================================
// ポーズ判定
// ================================================================
function checkPoseTrigger(lm) {
    var p = POSE_PARAMS;
    var nose = lm[0], ls = lm[11], rs = lm[12], le = lm[13], re = lm[14];
    var lw = lm[15], rw = lm[16], lh = lm[23], rh = lm[24];

    var ax   = needsRotate ? 'x' : 'y';
    var hipY = (lh[ax] + rh[ax]) / 2;
    var hdY  = nose[ax];

    var lwYOk, rwYOk;
    if (needsRotate) {
        lwYOk = lw[ax] < hdY && lw[ax] > hipY - p.yMargin;
        rwYOk = rw[ax] < hdY && rw[ax] > hipY - p.yMargin;
    } else {
        lwYOk = lw[ax] > hdY && lw[ax] < hipY + p.yMargin;
        rwYOk = rw[ax] > hdY && rw[ax] < hipY + p.yMargin;
    }

    var szAvg = (ls.z + rs.z) / 2;
    var lwZOk = lw.z - szAvg < -p.zThresh;
    var rwZOk = rw.z - szAvg < -p.zThresh;

    function angle(a, b, c) {
        var bax=a.x-b.x, bay=a.y-b.y, baz=a.z-b.z;
        var bcx=c.x-b.x, bcy=c.y-b.y, bcz=c.z-b.z;
        var dot=bax*bcx+bay*bcy+baz*bcz;
        var mA=Math.sqrt(bax*bax+bay*bay+baz*baz);
        var mC=Math.sqrt(bcx*bcx+bcy*bcy+bcz*bcz);
        if (mA<1e-6||mC<1e-6) return 0;
        return Math.acos(Math.max(-1,Math.min(1,dot/(mA*mC))))*180/Math.PI;
    }
    var lwElbowOk = angle(ls,le,lw) >= p.elbowMin;
    var rwElbowOk = angle(rs,re,rw) >= p.elbowMin;
    var VIS = p.visThresh;
    var lwVisOk = (lw.visibility||0)>=VIS && (le.visibility||0)>=VIS;
    var rwVisOk = (rw.visibility||0)>=VIS && (re.visibility||0)>=VIS;

    var handOpenOk = !useHand, fingerUpOk = !useHand;
    if (useHand && lastHandResult && lastHandResult.landmarks && lastHandResult.landmarks.length > 0) {
        for (var hlm of lastHandResult.landmarks) {
            function dist3(a, b) {
                var dx=a.x-b.x, dy=a.y-b.y, dz=a.z-b.z;
                return Math.sqrt(dx*dx+dy*dy+dz*dz);
            }
            var ds = [dist3(hlm[8],hlm[5]),dist3(hlm[12],hlm[9]),dist3(hlm[16],hlm[13]),dist3(hlm[20],hlm[17])];
            if (ds.filter(function(d){return d>=p.fingerThresh;}).length >= 3) handOpenOk = true;
            var vx = needsRotate ? hlm[9].x-hlm[0].x : -(hlm[9].y-hlm[0].y);
            if (vx >= p.fingerUpThr) fingerUpOk = true;
        }
    }

    var allOk = ((lwYOk&&lwZOk&&lwElbowOk&&lwVisOk)||(rwYOk&&rwZOk&&rwElbowOk&&rwVisOk)) && handOpenOk && fingerUpOk;

    if (allOk) { contFrames++; }
    else { contFrames = Math.max(0, contFrames-1); if (contFrames===0) triggered=false; }

    if (contFrames >= p.minFrames && !triggered) { triggered=true; onPoseTrigger(); }

    updateCondUI({
        wristYOk: lwYOk||rwYOk, wristZOk: lwZOk||rwZOk,
        elbowOk : lwElbowOk||rwElbowOk, visOk: lwVisOk||rwVisOk,
        handOpenOk, fingerUpOk,
    });
    updateFrameBar();
    updatePoseStatus(allOk);
}

function updateCondUI(data) {
    function setIcon(id, ok) {
        var el = document.getElementById(id);
        if (!el) return;
        if (ok==null) { el.className='cond-icon'; el.textContent='?'; return; }
        el.className='cond-icon '+(ok?'ok':'ng'); el.textContent=ok?'✓':'✗';
    }
    function setRow(el, ok) {
        if (!el) return;
        if (ok==null) el.classList.remove('ok');
        else if (ok) el.classList.add('ok');
        else el.classList.remove('ok');
    }
    var rows = {
        'wrist-y'  : document.querySelector('.cond-row:has(#icon-wrist-y)'),
        'wrist-z'  : document.querySelector('.cond-row:has(#icon-wrist-z)'),
        'elbow'    : document.querySelector('.cond-row:has(#icon-elbow)'),
        'vis'      : document.querySelector('.cond-row:has(#icon-vis)'),
        'hand'     : document.getElementById('cond-hand'),
        'finger-up': document.getElementById('cond-finger-up'),
    };
    if (!data) {
        ['wrist-y','wrist-z','elbow','vis','hand','finger-up'].forEach(function(k) {
            setIcon('icon-'+k,null); setRow(rows[k],null);
        });
        return;
    }
    setIcon('icon-wrist-y',data.wristYOk); setRow(rows['wrist-y'],data.wristYOk);
    setIcon('icon-wrist-z',data.wristZOk); setRow(rows['wrist-z'],data.wristZOk);
    setIcon('icon-elbow',  data.elbowOk);  setRow(rows['elbow'],  data.elbowOk);
    setIcon('icon-vis',    data.visOk);    setRow(rows['vis'],    data.visOk);
    setIcon('icon-hand',      useHand?data.handOpenOk:null); setRow(rows['hand'],      useHand?data.handOpenOk:null);
    setIcon('icon-finger-up', useHand?data.fingerUpOk:null); setRow(rows['finger-up'], useHand?data.fingerUpOk:null);
}
function updateFrameBar() {
    var bar=document.getElementById('frame-bar'); if(!bar)return;
    var pct=Math.min(100,Math.round(contFrames/POSE_PARAMS.minFrames*100));
    bar.style.width=pct+'%'; bar.textContent=contFrames+' / '+POSE_PARAMS.minFrames;
    bar.className=pct>=100?'full':'';
    var el=document.getElementById('val-cont'); if(el)el.textContent=contFrames;
}
function updatePoseStatus(detected) {
    var el=document.getElementById('val-detected'); if(!el)return;
    el.textContent=detected?'検出':'未検出';
    el.className='stat-value '+(detected?'ok':'ng');
}

// ================================================================
// ポーズトリガー → イベントモード
// 撮影時は1920×1080に解像度を上げてMODNetで高品質処理
// ================================================================
function onPoseTrigger() {
    mode = MODE_EVENT;

    // まず現在の映像をキャプチャ（低解像度でよい）
    var captureDataUrl = canvasMain.toDataURL('image/jpeg', 0.92);
    var captureImg = document.getElementById('capture-img');
    captureImg.style.transition = ''; captureImg.style.opacity = '1';
    captureImg.src = captureDataUrl; captureImg.style.display = 'block';
    canvasMain.style.display = 'none';

    flashScreenFast(function() {
        shakeScreen(function(){});
        setTimeout(function(){ shakeScreen(function(){}); }, 320);
        setTimeout(function() {
            flashScreenFast(function() {
                setTimeout(function() {
                    flashScreenFast(async function() {
                        // 解像度を1920×1080に上げてから撮影
                        var hiResDataUrl = await captureHiRes();
                        animateLogo(function() {
                            uploadImage(hiResDataUrl || captureDataUrl);
                        });
                    });
                }, 250);
            });
        }, 170);
    });
}

// 高解像度撮影（1920×1080 → MODNet処理 → 背景合成）
async function captureHiRes() {
    try {
        // カメラを1920×1080に切り替え
        if (videoTrack) {
            await videoTrack.applyConstraints({
                width: { ideal: 1920 }, height: { ideal: 1080 }
            });
            // 安定を待つ
            await new Promise(function(r) { setTimeout(r, 500); });
        }

        var vw = videoEl.videoWidth;
        var vh = videoEl.videoHeight;

        // 撮影用canvas（回転後のサイズ）
        var capCv = document.createElement('canvas');
        var ow = needsRotate ? vh : vw;
        var oh = needsRotate ? vw : vh;
        capCv.width  = ow;
        capCv.height = oh;
        var capCtx = capCv.getContext('2d');

        if (needsRotate) {
            capCtx.save();
            capCtx.translate(0, oh);
            capCtx.rotate(-Math.PI / 2);
            capCtx.drawImage(videoEl, 0, 0, vw, vh);
            capCtx.restore();
        } else {
            capCtx.drawImage(videoEl, 0, 0, vw, vh);
        }

        // MODNet用にパディング（32の倍数に）
        var padW = Math.ceil(ow / 32) * 32;
        var padH = Math.ceil(oh / 32) * 32;
        var hiPadCv  = document.createElement('canvas');
        hiPadCv.width  = padW;
        hiPadCv.height = padH;
        var hiPadCtx = hiPadCv.getContext('2d');
        hiPadCtx.fillStyle = '#000';
        hiPadCtx.fillRect(0, 0, padW, padH);
        hiPadCtx.drawImage(capCv, 0, 0, ow, oh);

        // MODNet高解像度推論
        var maskTensor = await runModNetHiRes(hiPadCv);

        if (!maskTensor) {
            // MODNetが失敗した場合は低解像度合成で代替
            return compositeWithCurrentMask(capCv);
        }

        // マスクを元サイズにリサイズして合成
        var maskW = maskTensor.dims[3];
        var maskH = maskTensor.dims[2];
        var maskData = maskTensor.data;

        // マスクcanvas作成
        var maskCv = document.createElement('canvas');
        maskCv.width  = ow;
        maskCv.height = oh;
        var maskCtx = maskCv.getContext('2d');

        // Float32 → ImageData（RGBA）
        var imgData = maskCtx.createImageData(maskW, maskH);
        for (var i = 0; i < maskW * maskH; i++) {
            var v = (maskData[i] * 255) | 0;
            imgData.data[i*4]   = v;
            imgData.data[i*4+1] = v;
            imgData.data[i*4+2] = v;
            imgData.data[i*4+3] = 255;
        }
        var tmpCv = document.createElement('canvas');
        tmpCv.width = maskW; tmpCv.height = maskH;
        tmpCv.getContext('2d').putImageData(imgData, 0, 0);

        // マスクを元サイズ(ow×oh)にリサイズ
        maskCtx.drawImage(tmpCv, 0, 0, maskW, maskH, 0, 0, ow, oh);
        var finalMask = maskCtx.getImageData(0, 0, ow, oh);

        // 背景画像と合成
        var outCv  = document.createElement('canvas');
        outCv.width = ow; outCv.height = oh;
        var outCtx = outCv.getContext('2d');

        // 背景を描画
        var bgImg = bgImages[bgKey];
        if (bgImg) {
            outCtx.drawImage(bgImg, 0, 0, ow, oh);
        } else {
            outCtx.fillStyle = '#141428';
            outCtx.fillRect(0, 0, ow, oh);
        }

        // カメラ映像をアルファマスクで合成
        var camData = capCtx.getImageData(0, 0, ow, oh);
        var bgData  = outCtx.getImageData(0, 0, ow, oh);
        var outData = outCtx.createImageData(ow, oh);
        for (var j = 0; j < ow * oh; j++) {
            var alpha = finalMask.data[j*4] / 255;
            outData.data[j*4]   = camData.data[j*4]   * alpha + bgData.data[j*4]   * (1-alpha);
            outData.data[j*4+1] = camData.data[j*4+1] * alpha + bgData.data[j*4+1] * (1-alpha);
            outData.data[j*4+2] = camData.data[j*4+2] * alpha + bgData.data[j*4+2] * (1-alpha);
            outData.data[j*4+3] = 255;
        }
        outCtx.putImageData(outData, 0, 0);

        // カメラを1280×720に戻す
        if (videoTrack) {
            videoTrack.applyConstraints({
                width: { ideal: 1280 }, height: { ideal: 720 }
            }).catch(function(){});
        }

        return outCv.toDataURL('image/jpeg', 0.95);

    } catch(e) {
        console.error('captureHiRes error:', e);
        if (videoTrack) {
            videoTrack.applyConstraints({
                width: { ideal: 1280 }, height: { ideal: 720 }
            }).catch(function(){});
        }
        return null;
    }
}

// フォールバック: 現在のWebGLマスクで合成
function compositeWithCurrentMask(capCv) {
    var outCv  = document.createElement('canvas');
    outCv.width  = capCv.width;
    outCv.height = capCv.height;
    var outCtx = outCv.getContext('2d');
    var bgImg = bgImages[bgKey];
    if (bgImg) outCtx.drawImage(bgImg, 0, 0, capCv.width, capCv.height);
    outCtx.drawImage(capCv, 0, 0);
    return outCv.toDataURL('image/jpeg', 0.92);
}

function shakeScreen(onComplete) {
    var w=document.body, dur=500, aX=90, aY=15;
    popmotion.animate({
        from:0, to:1, duration:dur,
        onUpdate: function(v) {
            var t=v*dur, d=1-v;
            w.style.transform='translate('+(Math.sin(t*0.15)*aX*d)+'px,'+(Math.cos(t*0.09)*aY*d)+'px)';
        },
        onComplete: function(){ w.style.transform=''; onComplete(); }
    });
}
function animateLogo(onComplete) {
    logoImg.style.top='1800px'; logoImg.style.opacity='0';
    popmotion.animate({
        from:{top:1800,opacity:0}, to:{top:1300,opacity:1}, duration:2000,
        ease:popmotion.cubicBezier(0,0.6,0.5,1.0),
        onUpdate:function(v){ logoImg.style.top=v.top+'px'; logoImg.style.opacity=v.opacity; },
        onComplete:onComplete
    });
}
function flashScreenFast(onComplete) {
    flashOverlay.style.opacity='1'; flashOverlay.style.transition='none';
    setTimeout(function(){
        flashOverlay.style.transition='opacity 0.3s ease';
        flashOverlay.style.opacity='0';
        if(onComplete) onComplete();
    }, 60);
}

function compositeCapture(captureDataUrl) {
    var oc=document.createElement('canvas'); oc.width=1080; oc.height=1920;
    var octx=oc.getContext('2d');
    var ci=new Image(); ci.src=captureDataUrl;
    octx.drawImage(ci,0,0,1080,1920);
    octx.drawImage(logoImg,0,parseInt(logoImg.style.top)||1300,1080,600);
    return oc.toDataURL('image/jpeg',0.92);
}

function uploadImage(dataUrl) {
    // ロゴを合成
    var finalUrl = compositeCapture(dataUrl);
    var base64=finalUrl.split(',')[1];
    __fetch_request_json({
        url: url_host+'/api/user_contents_generator.php',
        body:{capture_data64:base64},
        on_success:function(json){
            var userDir=json.dir||json.user_dir||'';
            showMsg('アップロードしました');
            var url=url_host+'/content.html?ud='+userDir;
            showQRCode(url);
            if(conf.qrcode_print){ printQR(url); }
            else{ showMsg('プリント完了'); resetToStandby(4000); }
        },
        on_error:function(){ showAlert('アップロードが失敗しました。'); resetToStandby(4000); }
    });
}

function showQRCode(url) {
    var el=document.getElementById('qr-display'); if(!el)return;
    el.innerHTML=''; el.style.padding='10px';
    if(typeof QRCode==='undefined'){el.textContent=url;return;}
    var w=document.createElement('div');
    w.style.cssText='display:inline-block;background:#fff;padding:6px;line-height:0';
    el.appendChild(w);
    new QRCode(w,{text:url,width:120,height:120,colorDark:'#000000',colorLight:'#ffffff',correctLevel:QRCode.CorrectLevel.M});
    var s=document.createElement('div');
    s.style.cssText='font-size:9px;color:#888;word-break:break-all;margin-top:4px;text-align:left';
    s.textContent=url; el.appendChild(s);
}

function printQR(url) {
    var li=new Image();
    li.onload=function(){_doPrint(url,li);};
    li.onerror=function(){_doPrint(url,null);};
    li.src='img/logo-bw-400x300.png';
}
function _doPrint(url, li) {
    var PW=576, cv=document.createElement('canvas'); cv.width=PW;
    var lW=400,lH=300,lX=Math.round((PW-lW)/2),mt=20;
    cv.height=mt+lH+20;
    var ctx=cv.getContext('2d');
    ctx.fillStyle='#ffffff'; ctx.fillRect(0,0,cv.width,cv.height);
    if(li) ctx.drawImage(li,lX,mt,lW,lH);
    try {
        var ep=new epson.ePOSDevice();
        ep.connect(printer_ip_addr||'',8008,function(r){
            if(r!=='OK'&&r!=='SSL_CONNECT_OK'){showAlert('プリンターが接続されていません。');resetToStandby(4000);return;}
            ep.createDevice('local_printer',ep.DEVICE_TYPE_PRINTER,{crypto:false,buffer:false},function(pr,code){
                if(code!=='OK'||!pr){showAlert('プリンターが接続されていません。');resetToStandby(4000);return;}
                pr.addTextAlign(pr.ALIGN_LEFT);
                pr.addImage(ctx,0,0,cv.width,cv.height,pr.COLOR_1,pr.MODE_MONO);
                pr.addTextAlign(pr.ALIGN_CENTER);
                pr.addSymbol(url,pr.SYMBOL_QRCODE_MODEL_2,pr.LEVEL_M,6,0,0);
                pr.addFeedLine(2);
                pr.addTextAlign(pr.ALIGN_LEFT);
                pr.addTextLang('ja'); pr.addTextFont(pr.FONT_B); pr.addTextSize(1,1);
                pr.addText('　　　　公式サイトにアクセスして、グローグと撮った\n　　　　写真をダウンロードしてください。\n');
                pr.addFeedLine(3); pr.addCut(pr.CUT_FEED);
                pr.onreceive=function(){ep.deleteDevice(pr,function(){});ep.disconnect();showMsg('プリント完了');resetToStandby(4000);};
                pr.onerror=function(){ep.deleteDevice(pr,function(){});ep.disconnect();showAlert('プリンターが接続されていません。');resetToStandby(4000);};
                pr.send();
            });
        });
    } catch(e){ showAlert('プリンターが接続されていません。'); resetToStandby(4000); }
}

function resetToStandby(delay) {
    setTimeout(function() {
        var ci=document.getElementById('capture-img'), lm=document.getElementById('last-msg');
        hideMsg();
        ci.style.transition='opacity 1.5s ease'; ci.style.opacity='0';
        setTimeout(function(){ logoImg.style.transition='top 0.2s ease-in,opacity 0.2s ease-in'; logoImg.style.top='-700px'; logoImg.style.opacity='0'; },1300);
        setTimeout(function(){
            ci.style.transition=''; ci.style.opacity='0'; ci.style.display='none';
            setTimeout(function(){
                lm.style.transition='opacity 0.3s ease'; lm.style.opacity='1';
                setTimeout(function(){
                    lm.style.transition='opacity 2s ease'; lm.style.opacity='0';
                    setTimeout(function(){
                        logoImg.style.transition=''; logoImg.style.top='1800px';
                        contFrames=0; triggered=false; mode=MODE_STANDBY; lastVideoTime=-1;
                        canvasMain.style.opacity='0'; canvasMain.style.transition=''; canvasMain.style.display='block';
                        requestAnimationFrame(function(){ requestAnimationFrame(function(){
                            canvasMain.style.transition='opacity 4s ease'; canvasMain.style.opacity='1';
                        });});
                        setTimeout(function(){ canvasMain.style.transition=''; canvasMain.style.opacity='1'; },4000);
                    },3000);
                },4000);
            },2000);
        },1500);
    },delay);
}

function showMsg(text){ var el=document.getElementById('msg-overlay'); if(el){el.textContent=text; el.style.opacity='0.5';} }
function hideMsg(){ var el=document.getElementById('msg-overlay'); if(el)el.style.opacity='0'; }
function showAlert(msg){ alertText.textContent=msg; alertOverlay.classList.add('visible'); }
function setStatus(msg,isErr){
    var spStatus=document.getElementById('sp-status');
    if(!spStatus)return;
    spStatus.textContent=msg; spStatus.style.color=isErr?'#e05050':'#888';
}

// ================================================================
// コンソールオーバーレイ
// ================================================================
(function(){
    var MAX=200, body, overlay;
    function setup(){
        overlay=document.getElementById('console-overlay');
        body=document.getElementById('console-body');
        var tog=document.getElementById('console-toggle');
        if(tog)tog.addEventListener('click',function(){overlay.classList.toggle('open');});
        var cls=document.getElementById('console-close');
        if(cls)cls.addEventListener('click',function(){overlay.classList.remove('open');});
        var clr=document.getElementById('console-clear');
        if(clr)clr.addEventListener('click',function(){body.innerHTML='';});
    }
    function addLine(cls,args){
        if(!body)return;
        var text=Array.from(args).map(function(a){
            if(a===null)return 'null'; if(a===undefined)return 'undefined';
            if(typeof a==='object'){try{return JSON.stringify(a);}catch(e){return String(a);}}
            return String(a);
        }).join(' ');
        var line=document.createElement('div'); line.className=cls; line.textContent=text;
        body.appendChild(line);
        while(body.children.length>MAX)body.removeChild(body.firstChild);
        body.scrollTop=body.scrollHeight;
    }
    var _l=console.log.bind(console), _w=console.warn.bind(console), _e=console.error.bind(console);
    console.log  =function(){_l.apply(console,arguments); addLine('clog-log',  arguments);};
    console.warn =function(){_w.apply(console,arguments); addLine('clog-warn', arguments);};
    console.error=function(){_e.apply(console,arguments); addLine('clog-error',arguments);};
    window.addEventListener('error',function(e){addLine('clog-error',[e.message+' ('+e.filename+':'+e.lineno+')']);});
    document.addEventListener('DOMContentLoaded',setup);
})();

document.addEventListener('DOMContentLoaded', init);
