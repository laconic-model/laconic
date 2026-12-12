(() => {
  const $ = selector => document.querySelector(selector)
  const all = selector => [...document.querySelectorAll(selector)]
  const menu = $('#site-nav')
  const toggle = $('.menu-toggle')
  const menuLinks = all('#site-nav a')
  const targets = menuLinks.map(link => $(link.hash))

  function setMenu(open) {
    menu.classList.toggle('open', open)
    toggle.setAttribute('aria-expanded', String(open))
    toggle.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation')
    toggle.querySelector('use').setAttribute('href', open ? '#i-close' : '#i-menu')
  }
  toggle.addEventListener('click', () => setMenu(!menu.classList.contains('open')))
  document.addEventListener('click', e => {
    if (!toggle.contains(e.target) && menu.classList.contains('open')) setMenu(false)
  })
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.classList.contains('open')) {
      setMenu(false)
      toggle.focus()
    }
  })
  function highlight() {
    let active = targets.findLastIndex(section => section.getBoundingClientRect().top <= 125)
    if (window.scrollY + innerHeight >= document.documentElement.scrollHeight - 3) active = targets.length - 1
    menuLinks.forEach((link, i) => {
      if (i === active) link.setAttribute('aria-current', 'location')
      else link.removeAttribute('aria-current')
    })
  }
  window.addEventListener('scroll', highlight, {passive: true})
  window.addEventListener('resize', highlight)
  window.addEventListener('load', highlight)
  highlight()

  const samples = all('.specimen')
  const names = ['Keratinizing SCC', 'Intermediate SCC', 'Nonkeratinizing SCC']
  const sizes = ['large', 'small', 'medium']
  let current = 0
  all('[data-turn]').forEach(button => button.addEventListener('click', () => {
    current = (current + Number(button.dataset.turn) + samples.length) % samples.length
    samples.forEach((sample, i) => {
      sample.classList.remove(...sizes)
      sample.classList.add(sizes[(i - current + samples.length) % samples.length])
    })
    $('.pattern').textContent = names[current]
  }))

  function connectPanels(selector) {
    const controls = all(selector)
    const panels = controls.map(btn => document.getElementById(btn.getAttribute('aria-controls')))
    function choose(index) {
      controls.forEach((btn, i) => {
        btn.setAttribute('aria-pressed', String(i === index))
        panels[i].hidden = i !== index
      })
    }
    controls.forEach((btn, i) => {
      btn.addEventListener('click', () => choose(i))
      btn.addEventListener('keydown', event => {
        const change = {ArrowRight: 1, ArrowLeft: -1, ArrowDown: 1, ArrowUp: -1}[event.key]
        if (!change) return
        event.preventDefault()
        const next = (i + change + controls.length) % controls.length
        choose(next)
        controls[next].focus()
      })
    })
    choose(0)
  }
  connectPanels('[data-stage]')
  connectPanels('[data-bench]')

  const dialog = $('#viewer')
  const image = $('#enlarged')
  all('[data-figure]').forEach(link => {
    link.addEventListener('click', e => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || !dialog.showModal) return
      e.preventDefault()
      image.src = link.href
      image.alt = link.querySelector('img').alt
      $('#figure-description').textContent = image.alt
      $('#full-image').href = link.href
      dialog.showModal()
      $('.image-area').scrollLeft = 0
    })
  })
  $('#close').addEventListener('click', () => dialog.close())
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close()
  })

  let timeout
  $('#copy').addEventListener('click', async () => {
    const bib = $('#bib')
    const label = $('#copy span')
    const status = $('.copy-status')
    status.textContent = ''
    let copied = false
    try {
      await navigator.clipboard.writeText(bib.textContent)
      copied = true
    } catch {
      const select = getSelection()
      const range = document.createRange()
      range.selectNodeContents(bib)
      select.removeAllRanges()
      select.addRange(range)
      try { copied = document.execCommand('copy') } catch {}
      if (copied) select.removeAllRanges()
    }
    if (copied) {
      clearTimeout(timeout)
      label.textContent = 'Copied'
      timeout = setTimeout(() => { label.textContent = 'Copy' }, 2000)
    } else status.textContent = 'Citation selected. Use your device’s copy command.'
  })
  document.documentElement.classList.add('enhanced')
})()
