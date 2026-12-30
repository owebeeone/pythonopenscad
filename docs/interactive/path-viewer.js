function setupInspector(root) {
    const edges = root.querySelectorAll('[data-edges]');
    const uses = root.querySelectorAll('[data-model]');
    function selectEdge(key) {
        const names = key.split(' + ');
        for (const item of edges) {
            item.classList.toggle('active', names.includes(item.dataset.edges) || item.dataset.edges === key);
        }
        for (const line of document.querySelectorAll('#listing span')) {
            line.classList.toggle('definition', names.includes(line.dataset.edge));
        }
        const details = root.querySelector('[data-details]');
        details.replaceChildren(document.createTextNode(names.length > 1 ? 'Join between ' : 'Defined here · '));
        for (const name of names) {
            const link = Array.from(edges).find(el => el.dataset.edges === name && el.classList.contains('choice'));
            if (link) {
                details.append(link.cloneNode(true), ' ');
            }
        }
    }
    function selectModel(key) {
        for (const item of uses) {
            item.classList.toggle('active', item.dataset.model === key);
        }
        for (const panel of root.querySelectorAll('[data-panel]')) {
            panel.hidden = panel.dataset.panel !== key;
        }
        for (const line of document.querySelectorAll('#listing span')) {
            line.classList.toggle('use', line.dataset.use === key);
        }
    }
    for (const item of [...edges, ...uses]) {
        item.addEventListener('click', event => {
            if (event.ctrlKey || event.metaKey || event.shiftKey) {
                return;
            }
            event.preventDefault();
            if (item.dataset.edges) {
                selectEdge(item.dataset.edges);
            } else {
                selectModel(item.dataset.model);
            }
        });
    }
    selectEdge(root.dataset.first || 'right');
    selectModel('linear');
}
for (const root of document.querySelectorAll('.inspector')) {
    setupInspector(root);
}

function setupLayers(root) {
    const sections = root.querySelectorAll('[data-section]');
    const positions = JSON.parse(root.querySelector('.positions').textContent);
    const slider = root.querySelector('input');
    const [previous, next] = root.querySelectorAll('button');
    const viewer = root.querySelector('model-viewer');
    const loop = root.querySelector('polygon');
    const ghost = sections[0].querySelector('svg').cloneNode(true);
    ghost.classList.add('ghost');
    ghost.setAttribute('aria-hidden', 'true');
    for (const anchor of ghost.querySelectorAll('a')) {
        anchor.replaceWith(...anchor.querySelectorAll('path'));
    }
    root.querySelector('.sections').prepend(ghost);
    let current = 0;
    let frame = 0;

    function project() {
        if (!viewer.loaded) {
            return;
        }
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(() => {
            const points = positions[current].map((_, i) => viewer.queryHotspot('hotspot-' + i)?.canvasPosition);
            if (points.every(Boolean)) {
                loop.setAttribute('points', points.map(p => p.x + ',' + p.y).join(' '));
            }
        });
    }

    function place() {
        if (viewer.loaded) {
            positions[current].forEach((point, i) => {
                viewer.updateHotspot({name: 'hotspot-' + i, position: point.join(' ')});
            });
            requestAnimationFrame(project);
        }
    }

    const dots = root.querySelectorAll('.chart circle');
    for (const dot of dots) {
        dot.addEventListener('click', () => show(Number(dot.dataset.index)));
    }

    function show(index) {
        dots[current].classList.remove('selected');
        dots[index].classList.add('selected');
        sections[current].hidden = true;
        current = index;
        const section = sections[current];
        section.hidden = false;
        ghost.style.visibility = index ? 'visible' : 'hidden';
        slider.value = index;
        previous.disabled = index === 0;
        next.disabled = index === sections.length - 1;
        root.querySelector('#counter').textContent = (index + 1) + ' / ' + sections.length;
        root.querySelector('#summary').textContent = section.dataset.label;
        slider.setAttribute('aria-valuetext', (index + 1) + ' · ' + section.dataset.label);
        for (const line of document.querySelectorAll('#listing span')) {
            line.classList.toggle('driver', line.id === 'L' + section.dataset.line);
        }
        place();
    }

    slider.addEventListener('input', () => show(slider.valueAsNumber));
    previous.addEventListener('click', () => show(current - 1));
    next.addEventListener('click', () => show(current + 1));
    viewer.addEventListener('load', place);
    viewer.addEventListener('camera-change', project);
    new ResizeObserver(project).observe(viewer);
    root.querySelector('.scrub').hidden = false;
    show(Math.floor(sections.length / 2));
}
for (const root of document.querySelectorAll('.sweep')) {
    setupLayers(root);
}
