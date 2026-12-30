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
    selectEdge('right');
    selectModel('linear');
}
for (const root of document.querySelectorAll('.inspector')) {
    setupInspector(root);
}
