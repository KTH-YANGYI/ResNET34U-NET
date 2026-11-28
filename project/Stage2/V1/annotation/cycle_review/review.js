'use strict';

const $ = id => document.getElementById(id);
const original = $('original');
const edited = $('edited');
const viewports = [...document.querySelectorAll('.viewport')];
const labels = {draft: 'Draft', crack: 'Crack confirmed', empty: 'No visible crack', review: 'Flagged'};
let frames = new Map();
let proposals = {};
let manualOnly = false;
let state = {frames: {}, revision: 0, submitted_revision: null};
let current;
let drawing;
let photo;
let loading = false;
let saving = false;
let changed = false;
let removing = false;
let selection = null;
const undoHistory = [];
const modes = {locate: 'Locations', overlay: 'Overlay', mask: 'Mask'};
let mode = 'locate';
let selectedRegion = -1;
let frameLoad = 0;

async function request(path, data) {
    const options = data === undefined ? undefined : {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data),
    };
    const response = await fetch(path, options);
    if (!response.ok) {
        const result = await response.json().catch(() => ({}));
        throw Error(result.error || response.statusText);
    }
    return response.json();
}

function message(text) { $('status').textContent = text; }

function count() {
    const all = Object.values(state.frames).filter(record => record.decision !== 'draft');
    const flagged = all.filter(record => record.decision === 'review').length;
    $('summary').textContent = `${all.length - flagged} confirmed · ${flagged} flagged · ${frames.size} total${state.submitted_revision === state.revision ? ' · Submitted' : ''}`;
    $('finish').disabled = saving || loading || changed || !all.length
        || (manualOnly && all.length < frames.size) || state.submitted_revision === state.revision;
}

function frameMenu() {
    const filter = $('filter').value;
    const entries = [...frames.values()].filter(row => {
        const decision = state.frames[row.sample_id]?.decision;
        return row.sample_id === current?.sample_id || filter === 'all' || (filter === 'first' && row.batch === 'First review')
            || (filter === 'pending' && (!decision || decision === 'draft')) || (filter === 'review' && decision === 'review');
    });
    $('frame').replaceChildren(...entries.map(row => {
        const decision = state.frames[row.sample_id]?.decision;
        const text = `${row.specimen} · ${row.view} · ${Number(row.time_seconds).toFixed(2)} s`;
        return new Option(`${text} · ${decision ? labels[decision] : 'Unreviewed'}`, row.sample_id);
    }));
    if (current && entries.some(row => row.sample_id === current.sample_id)) $('frame').value = current.sample_id;
    if (!entries.length) $('frame').add(new Option('No matching frames', ''));
    controls();
}

function controls() {
    const locked = loading || saving || Boolean(selection);
    const menu = $('frame');
    const index = menu.selectedIndex;
    const frameCount = menu.value ? menu.options.length : 0;
    const regionCount = photo ? drawing.regions.length : 0;
    $('frame-position').textContent = frameCount ? `Frame ${index + 1}/${frameCount}` : '';
    $('prev').disabled = locked || index <= 0;
    $('next').disabled = locked || index < 0 || index >= $('frame').options.length - 1;
    $('frame').disabled = locked;
    $('filter').disabled = locked;
    for (const id of ['crack', 'empty', 'flag', 'note', 'undo', 'clear', 'close', 'restore', 'remove']) {
        $(id).disabled = locked || !photo;
    }
    $('close').disabled ||= !drawing || drawing.points.length < 3;
    $('undo').disabled ||= !undoHistory.length && !drawing?.regions.length && !drawing?.points.length;
    $('restore').disabled ||= !current || !Object.hasOwn(proposals, current.sample_id);
    $('remove').disabled ||= !drawing?.regions.length;
    $('region-prev').disabled = $('region-next').disabled = locked || !regionCount;
    const zoom = $('zoom');
    zoom.disabled = locked || !photo;
    $('zoom-out').disabled = zoom.disabled || zoom.selectedIndex === 0;
    $('zoom-fit').disabled = $('zoom-out').disabled;
    $('zoom-in').disabled = zoom.disabled || zoom.selectedIndex === zoom.options.length - 1;
    $('region-count').textContent = selectedRegion < 0
        ? `Regions: ${regionCount}` : `Region ${selectedRegion + 1}/${regionCount}`;
    count();
}

function pathFor(region) {
    const shape = new Path2D();
    region.forEach(([x, y], i) => i ? shape.lineTo(x, y) : shape.moveTo(x, y));
    shape.closePath();
    return shape;
}

function regionBounds(region) {
    const xs = region.map(([x]) => x);
    const ys = region.map(([, y]) => y);
    const size = 8 * edited.width / (edited.clientWidth || edited.width);
    const left = Math.max(0, Math.min(...xs) - size);
    const top = Math.max(0, Math.min(...ys) - size);
    return [left, top, Math.min(edited.width, Math.max(...xs) + size), Math.min(edited.height, Math.max(...ys) + size)];
}

function drawLocations(pen) {
    const scale = edited.width / (edited.clientWidth || edited.width);
    pen.font = `bold ${14 * scale}px Calibri, sans-serif`;
    pen.textBaseline = 'middle';
    drawing.regions.forEach((region, i) => {
        const [left, top, right, bottom] = regionBounds(region);
        const color = i === selectedRegion ? '#72e9ff' : '#ffe367';
        const label = String(i + 1);
        const width = pen.measureText(label).width + 10 * scale;
        const x = Math.min(edited.width - width, left);
        const y = Math.max(0, top - 20 * scale);
        pen.lineWidth = 4 * scale;
        pen.strokeStyle = '#15191b';
        pen.strokeRect(left, top, right - left, bottom - top);
        pen.lineWidth = 2 * scale;
        pen.strokeStyle = color;
        pen.strokeRect(left, top, right - left, bottom - top);
        pen.fillStyle = color;
        pen.fillRect(x, y, width, 20 * scale);
        pen.fillStyle = '#15191b';
        pen.fillText(label, x + 5 * scale, y + 10 * scale);
    });
}

function render() {
    if (!photo) return;
    const left = original.getContext('2d');
    const right = edited.getContext('2d');
    left.drawImage(photo, 0, 0);
    const status = changed ? 'Edited draft'
        : drawing.decision !== 'draft' ? labels[drawing.decision]
        : drawing.revision ? 'Saved draft' : manualOnly ? 'Manual annotation' : 'Unreviewed AI draft';
    $('right-title').textContent = `${status} · ${modes[mode]}`;
    if (mode === 'mask') {
        right.fillStyle = 'black';
        right.fillRect(0, 0, edited.width, edited.height);
        right.fillStyle = 'white';
        for (const region of drawing.regions) right.fill(pathFor(region));
        return;
    }
    right.drawImage(photo, 0, 0);
    if (mode === 'locate') { drawLocations(right); return; }
    const scale = edited.width / (edited.clientWidth || edited.width);
    const bounds = selection?.dragged ? selectionBounds() : null;
    drawing.regions.forEach((region, i) => {
        const shape = pathFor(region);
        const selected = bounds && withinSelection(region, bounds);
        right.fillStyle = selected ? 'rgba(255, 84, 101, .62)'
            : i === selectedRegion ? 'rgba(68, 222, 255, .50)' : 'rgba(255, 190, 61, .45)';
        right.fill(shape);
        right.strokeStyle = '#1a1e20';
        right.lineWidth = 3 * scale;
        right.stroke(shape);
        right.strokeStyle = selected ? '#ff9cab' : i === selectedRegion ? '#72e9ff' : '#ffe367';
        right.lineWidth = 1.5 * scale;
        right.stroke(shape);
    });
    if (drawing.points.length) {
        right.strokeStyle = '#ffe367';
        right.fillStyle = '#ffe367';
        right.lineWidth = 2 * scale;
        right.beginPath();
        drawing.points.forEach(([x, y], i) => i ? right.lineTo(x, y) : right.moveTo(x, y));
        right.stroke();
        for (const [x, y] of drawing.points) {
            right.beginPath();
            right.arc(x, y, 4, 0, 2 * Math.PI);
            right.fill();
        }
    }
    if (bounds) {
        const [left, top, rightEdge, bottom] = bounds;
        right.save();
        right.lineWidth = 2 * scale;
        right.strokeStyle = '#ff9cab';
        right.setLineDash([5 * scale, 3 * scale]);
        right.strokeRect(left, top, rightEdge - left, bottom - top);
        right.restore();
    }
}

function resize(preserveCenter = false) {
    if (!photo) return;
    const pane = viewports[0];
    const viewport = pane.getBoundingClientRect();
    const previous = original.getBoundingClientRect();
    const centerX = (viewport.left + pane.clientWidth / 2 - previous.left) / previous.width;
    const centerY = (viewport.top + pane.clientHeight / 2 - previous.top) / previous.height;
    const fit = Math.min(pane.clientWidth, pane.clientHeight * photo.width / photo.height);
    for (const canvas of [original, edited]) canvas.style.width = `${Math.floor(fit * Number($('zoom').value))}px`;
    if (preserveCenter) {
        for (const [i, canvas] of [original, edited].entries()) {
            const target = viewports[i];
            const bounds = target.getBoundingClientRect();
            const image = canvas.getBoundingClientRect();
            target.scrollLeft += image.left - bounds.left + centerX * image.width - target.clientWidth / 2;
            target.scrollTop += image.top - bounds.top + centerY * image.height - target.clientHeight / 2;
        }
    }
    render();
}

function applyZoom() {
    resize(true);
    controls();
}

function setMode(next) {
    if (next !== 'overlay') setRemove(false);
    mode = next;
    edited.dataset.mode = mode;
    for (const name of Object.keys(modes)) $(name).setAttribute('aria-pressed', name === mode);
    render();
}

function focusRegion(index) {
    if (!photo || !drawing.regions[index]) return;
    selectedRegion = index;
    if ($('zoom').value === '1') $('zoom').value = '2';
    resize();
    const [left, top, right, bottom] = regionBounds(drawing.regions[index]);
    for (const [i, canvas] of [original, edited].entries()) {
        const pane = viewports[i];
        const box = canvas.getBoundingClientRect();
        const viewport = pane.getBoundingClientRect();
        pane.scrollLeft += box.left - viewport.left + (left + right) / 2 * box.width / canvas.width - pane.clientWidth / 2;
        pane.scrollTop += box.top - viewport.top + (top + bottom) / 2 * box.height / canvas.height - pane.clientHeight / 2;
    }
    controls();
}

function changeDrawing() {
    changed = true;
    render();
    controls();
}

function rememberDrawing() {
    undoHistory.push({regions: drawing.regions.slice(), points: drawing.points.slice()});
    if (undoHistory.length > 50) undoHistory.shift();
}

function setRemove(active) {
    removing = active;
    if (!active) cancelSelection();
    edited.dataset.removing = String(active);
    $('remove').setAttribute('aria-pressed', active);
}

function showFrame(id) {
    if (!frames.has(id)) return;
    const row = frames.get(id);
    current = row;
    $('frame').value = id;
    const token = ++frameLoad;
    loading = true;
    changed = false;
    undoHistory.length = 0;
    setRemove(false);
    selectedRegion = -1;
    photo = null;
    $('zoom').value = '1';
    setMode(manualOnly ? 'overlay' : 'locate');
    for (const canvas of [original, edited]) {
        canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    }
    $('right-title').textContent = 'Loading frame…';
    message('');
    drawing = structuredClone(state.frames[id] || {
        regions: proposals[id]?.regions || [], points: [], note: '', decision: 'draft', revision: 0,
    });
    $('note').value = drawing.note;
    $('meta').textContent = `${row.specimen} · ${row.view} · ${Number(row.time_seconds).toFixed(2)} s · frame ${row.frame_index}`;
    const img = new Image();
    img.onload = () => {
        if (token !== frameLoad) return;
        photo = img;
        for (const canvas of [original, edited]) {
            canvas.width = img.width;
            canvas.height = img.height;
        }
        loading = false;
        resize();
        frameMenu();
        message(drawing.revision ? 'Saved' : manualOnly || proposals[id]?.regions.length ? '' : 'No region proposed.');
    };
    img.onerror = () => {
        if (token !== frameLoad) return;
        loading = false;
        $('right-title').textContent = 'Frame unavailable';
        controls();
        message('Could not load this frame.');
    };
    img.src = row.image;
    controls();
}

async function save(decision) {
    if (!photo || saving) return false;
    if (decision === 'crack') {
        if (drawing.points.length > 0 && drawing.points.length < 3) {
            message('Close or undo the open region before confirming.');
            return false;
        }
        if (drawing.points.length >= 3) {
            rememberDrawing();
            drawing.regions.push(drawing.points);
            drawing.points = [];
        }
        if (!drawing.regions.length) { message('Draw a region before confirming a crack.'); return false; }
    }
    const payload = {...drawing, decision, note: $('note').value.trim()};
    if (decision === 'empty') { payload.regions = []; payload.points = []; }
    saving = true;
    controls();
    try {
        const result = await request(`/api/frames/${current.sample_id}`, payload);
        state.frames[current.sample_id] = result.frame;
        state.revision = result.revision;
        drawing = structuredClone(result.frame);
        if (selectedRegion >= drawing.regions.length) selectedRegion = -1;
        changed = false;
        message('Saved');
        frameMenu();
        render();
        return true;
    } catch (error) {
        message(`Save failed: ${error.message}`);
        return false;
    } finally {
        saving = false;
        controls();
    }
}

async function navigate(id) {
    if (changed && !await save('draft')) {
        frameMenu();
        return;
    }
    showFrame(id);
}

$('filter').onchange = async () => {
    if (changed && !await save('draft')) return;
    current = null;
    frameMenu();
    if ($('frame').value) showFrame($('frame').value);
    else { current = null; photo = null; drawing = null; original.width = edited.width = 0; $('meta').textContent = ''; $('right-title').textContent = 'Annotation'; message('No matching frames.'); controls(); }
};
$('frame').onchange = () => navigate($('frame').value);
$('prev').onclick = () => navigate($('frame').options[$('frame').selectedIndex - 1].value);
$('next').onclick = () => navigate($('frame').options[$('frame').selectedIndex + 1].value);
$('zoom').onchange = applyZoom;
$('zoom-out').onclick = () => { $('zoom').selectedIndex -= 1; applyZoom(); };
$('zoom-fit').onclick = () => { $('zoom').selectedIndex = 0; applyZoom(); };
$('zoom-in').onclick = () => { $('zoom').selectedIndex += 1; applyZoom(); };
for (const name of Object.keys(modes)) $(name).onclick = () => setMode(name);
$('region-prev').onclick = () => focusRegion(selectedRegion < 1 ? drawing.regions.length - 1 : selectedRegion - 1);
$('region-next').onclick = () => focusRegion((selectedRegion + 1) % drawing.regions.length);
$('restore').onclick = () => {
    rememberDrawing();
    drawing.regions = structuredClone(proposals[current.sample_id].regions);
    drawing.points = [];
    selectedRegion = -1;
    changeDrawing();
};
$('remove').onclick = () => { setRemove(!removing); if (removing) setMode('overlay'); };
$('undo').onclick = () => {
    const previous = undoHistory.pop();
    if (previous) Object.assign(drawing, previous);
    else if (drawing.points.length) drawing.points.pop();
    else drawing.regions.pop();
    selectedRegion = -1;
    if (!drawing.regions.length) setRemove(false);
    changeDrawing();
    message('Drawing edit undone.');
};
$('clear').onclick = () => { rememberDrawing(); drawing.regions = []; drawing.points = []; selectedRegion = -1; setRemove(false); setMode('overlay'); changeDrawing(); };
$('close').onclick = () => { rememberDrawing(); drawing.regions.push(drawing.points); drawing.points = []; changeDrawing(); };
$('note').oninput = () => { changed = true; controls(); };
$('crack').onclick = () => save('crack');
$('empty').onclick = () => save('empty');
$('flag').onclick = () => save('review');
function imagePoint(event) {
    const box = edited.getBoundingClientRect();
    const x = Math.max(0, Math.min(photo.width - 1, (event.clientX - box.left) * photo.width / box.width));
    const y = Math.max(0, Math.min(photo.height - 1, (event.clientY - box.top) * photo.height / box.height));
    return [x, y];
}

function selectionBounds() {
    const [x1, y1] = selection.start;
    const [x2, y2] = selection.end;
    return [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
}

function withinSelection(region, [left, top, right, bottom]) {
    return region.every(([x, y]) => x >= left && x <= right && y >= top && y <= bottom);
}

function cancelSelection() {
    if (!selection) return;
    const pointerId = selection.pointerId;
    selection = null;
    if (edited.hasPointerCapture(pointerId)) edited.releasePointerCapture(pointerId);
    render();
    controls();
}

function updateSelection(event) {
    selection.end = imagePoint(event);
    selection.dragged ||= Math.hypot(event.clientX - selection.clientX, event.clientY - selection.clientY) >= 5;
}

edited.onpointerdown = event => {
    if (!photo || saving || selection || event.button !== 0 || mode === 'mask') return;
    const [x, y] = imagePoint(event);
    if (mode === 'locate') {
        const index = drawing.regions.findLastIndex(region => {
            const [left, top, right, bottom] = regionBounds(region);
            return x >= left && y >= top && x <= right && y <= bottom;
        });
        if (index !== -1) focusRegion(index);
        return;
    }
    if (removing) {
        selection = {pointerId: event.pointerId, clientX: event.clientX, clientY: event.clientY,
            start: [x, y], end: [x, y], dragged: false};
        edited.setPointerCapture(event.pointerId);
        controls();
        return;
    }
    rememberDrawing();
    drawing.points.push([Math.round(x * 10) / 10, Math.round(y * 10) / 10]);
    changeDrawing();
};
edited.onpointermove = event => {
    if (selection?.pointerId !== event.pointerId) return;
    updateSelection(event);
    render();
};
edited.onpointerup = event => {
    if (selection?.pointerId !== event.pointerId) return;
    updateSelection(event);
    const [x, y] = selection.end;
    const pen = edited.getContext('2d');
    const bounds = selection.dragged ? selectionBounds() : null;
    const clicked = bounds ? -1 : drawing.regions.findLastIndex(region => pen.isPointInPath(pathFor(region), x, y));
    const remaining = drawing.regions.filter((region, index) => bounds ? !withinSelection(region, bounds) : index !== clicked);
    const removed = drawing.regions.length - remaining.length;
    cancelSelection();
    if (!removed) return;
    rememberDrawing();
    drawing.regions = remaining;
    selectedRegion = -1;
    if (!remaining.length) setRemove(false);
    changeDrawing();
    message(`Removed ${removed} ${removed === 1 ? 'region' : 'regions'}.`);
};
edited.onpointercancel = edited.onlostpointercapture = event => {
    if (selection?.pointerId === event.pointerId) cancelSelection();
};

const shortcuts = new Map([
    ['a', 'prev'], ['d', 'next'], ['ArrowLeft', 'prev'], ['ArrowRight', 'next'],
    ['q', 'region-prev'], ['e', 'region-next'], ['[', 'region-prev'], [']', 'region-next'],
    ['w', 'zoom-in'], ['s', 'zoom-out'], ['x', 'zoom-fit'],
    ['1', 'locate'], ['2', 'overlay'], ['3', 'mask'], ['c', 'close'], ['r', 'remove'], ['z', 'undo'],
    ['Shift+s', 'crack'], ['Shift+v', 'empty'], ['Shift+n', 'empty'], ['Shift+f', 'flag'],
]);
document.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.isComposing || event.keyCode === 229) return;
    const target = event.target;
    if (target.isContentEditable || target.closest('input, textarea, select, [role="textbox"]')) return;
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    if (event.key === 'Escape' && removing) {
        setRemove(false);
        event.preventDefault();
        return;
    }
    const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    const id = shortcuts.get(event.shiftKey ? `Shift+${key}` : key);
    if (!id) return;
    event.preventDefault();
    if (loading || saving || selection || !photo || event.repeat || $(id).disabled) return;
    $(id).click();
});
for (const [i, pane] of viewports.entries()) pane.onscroll = () => {
    const other = viewports[1 - i];
    if (other.scrollLeft !== pane.scrollLeft) other.scrollLeft = pane.scrollLeft;
    if (other.scrollTop !== pane.scrollTop) other.scrollTop = pane.scrollTop;
};
window.addEventListener('resize', () => resize());
window.addEventListener('beforeunload', event => {
    if (!changed && !saving) return;
    event.preventDefault();
    event.returnValue = '';
});
$('finish').onclick = async () => {
    if (saving || changed) return;
    saving = true;
    controls();
    try {
        const result = await request('/api/finish', {revision: state.revision});
        state.submitted_revision = result.submitted_revision;
        message(manualOnly ? 'Independent review submitted.' : 'Submitted for M4 evaluation.');
    } catch (error) {
        message(`Submission failed: ${error.message}`);
    } finally {
        saving = false;
        controls();
    }
};

async function start() {
    const [saved, rows] = await Promise.all([request('/api/state'), request('/api/index')]);
    state = saved;
    manualOnly = saved.manual_only === true;
    if (manualOnly) {
        $('heading').textContent = document.title = 'Independent crack annotation';
        $('filter').querySelector('[value="first"]').remove();
        $('filter').querySelector('[value="all"]').textContent = 'Test frames';
        $('filter').value = 'all';
    } else {
        proposals = await request('/api/proposals');
        $('restore').hidden = false;
    }
    frames = new Map(rows.map(row => [row.sample_id, row]));
    frameMenu();
    showFrame($('frame').value);
}
start().catch(error => message(`Could not load review: ${error.message}`));
