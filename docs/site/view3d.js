// Add a "View in 3D" button to every picture that names a model, as in
// ![A mount](mount.png){ data-model="models/mount.glb" }. The viewer and the
// model are downloaded only when the button is pressed.
const local = path => new URL(path, import.meta.url).href

function button(label, action) {
  const result = document.createElement('button')
  result.type = 'button'
  result.textContent = label
  result.addEventListener('click', action)
  return result
}

for (const picture of document.querySelectorAll('img[data-model]')) {
  const frame = document.createElement('span')
  frame.className = 'model'
  picture.replaceWith(frame)
  const bar = document.createElement('span')
  bar.className = 'model-bar'
  const open = button('View in 3D', async () => {
    open.disabled = true
    open.textContent = 'Loading…'
    const stage = document.createElement('span')
    stage.className = 'model-stage'
    let view
    const close = () => {
      view?.dispose()
      stage.remove()
      picture.hidden = false
      open.disabled = false
      open.textContent = 'View in 3D'
      bar.replaceChildren(open)
    }
    try {
      const { showModel } = await import(local('anchorscad-viewer.js'))
      // Keep the picture's space, so that the page doesn't move.
      stage.style.width = `${picture.clientWidth}px`
      stage.style.height = `${Math.max(picture.clientHeight, 240)}px`
      picture.hidden = true
      frame.prepend(stage)
      view = await showModel(stage, local(picture.dataset.model), close)
      stage.querySelector('canvas').setAttribute('aria-label', `3D model: ${picture.alt}`)
      const axes = button('Axes', () => {
        const on = axes.getAttribute('aria-pressed') !== 'true'
        axes.setAttribute('aria-pressed', on)
        view.axes(on)
      })
      axes.setAttribute('aria-pressed', 'false')
      bar.replaceChildren(axes, button('Reset', () => view.reset()), button('Picture', () => { close(); open.focus() }))
    } catch (error) {
      console.error(error)
      close()
      open.textContent = 'The 3D view could not start'
    }
  })
  bar.append(open)
  frame.append(picture, bar)
}
