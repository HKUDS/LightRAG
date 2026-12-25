/**
 * Whether the browser can hand out a WebGL context. sigma (the graph renderer)
 * asks for `webgl2` first and falls back to `webgl`, and it throws
 * `Cannot read properties of null (reading 'blendFunc')` when neither exists,
 * e.g. with hardware acceleration switched off or inside a VM without a GPU.
 */
export const hasWebGLSupport = (): boolean => {
  try {
    const canvas = document.createElement('canvas')
    return Boolean(canvas.getContext('webgl2') || canvas.getContext('webgl'))
  } catch {
    return false
  }
}
