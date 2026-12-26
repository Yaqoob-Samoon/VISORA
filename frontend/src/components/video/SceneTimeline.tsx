import type { Scene } from '../../types/analysis'
import { formatDuration } from '../../utils/format'

interface Props {
  scenes: Scene[]
  duration: number
  currentTime: number
  onSeek: (ms: number) => void
}

export default function SceneTimeline({
  scenes,
  duration,
  currentTime,
  onSeek,
}: Props) {
  if (!duration || !scenes.length) return null

  return (
    <section className="rounded-xl border border-line bg-white p-5">
      <div className="mb-5 flex items-center justify-between">
        <h2 className="font-semibold">Scene timeline</h2>

        <span className="font-mono text-xs text-muted">
          {formatDuration(currentTime)} / {formatDuration(duration)}
        </span>
      </div>

      <div className="relative h-10 overflow-hidden rounded-lg bg-sidebar">
        {scenes.map(scene => {
          const active =
            currentTime >= scene.start_ms &&
            currentTime < scene.end_ms

          return (
            <button
              key={scene.id}
              title={`Scene ${scene.scene_number + 1}: ${
                scene.predictions[0]?.class_name ?? 'Unknown'
              }`}
              aria-label={`Play scene ${scene.scene_number + 1}`}
              onClick={() => onSeek(scene.start_ms)}
              className={`absolute top-0 h-full overflow-hidden border-r-2 border-white transition-colors ${
                active
                  ? 'bg-primary text-white'
                  : 'bg-primary-soft text-primary hover:bg-[#C6E1D6]'
              }`}
              style={{
                left: `${(scene.start_ms / duration) * 100}%`,
                width: `${(scene.duration_ms / duration) * 100}%`,
              }}
            >
              {scene.duration_ms / duration > 0.08 && (
                <span className="text-xs font-medium">
                  {scene.scene_number + 1}
                </span>
              )}
            </button>
          )
        })}

        <div
          className="pointer-events-none absolute top-0 h-full w-0.5 bg-ink"
          style={{
            left: `${Math.min(100, (currentTime / duration) * 100)}%`,
          }}
        />
      </div>

      <div className="mt-3 flex justify-between font-mono text-[11px] text-muted">
        <span>00:00</span>
        <span>{formatDuration(duration / 4)}</span>
        <span>{formatDuration(duration / 2)}</span>
        <span>{formatDuration(duration * 0.75)}</span>
        <span>{formatDuration(duration)}</span>
      </div>
    </section>
  )
}
