import type { Scene } from '../../types/analysis'

interface Props {
  scene: Scene
}

export default function PredictionPanel({ scene }: Props) {
  const best = scene.predictions[0]

  if (!best) {
    return (
      <div className="rounded-xl border border-line bg-white p-6">
        Predictions unavailable.
      </div>
    )
  }

  return (
    <section className="rounded-xl border border-line bg-white">
      <div className="border-b border-line p-5">
        <div className="flex items-center justify-between">
          <h2 className="font-semibold">Scene classification</h2>

          <span className="rounded-md bg-sidebar px-2 py-1 font-mono text-[11px] text-secondary">
            Scene {scene.scene_number + 1}
          </span>
        </div>

        <div className="mt-6">
          <p className="text-xs text-muted">Top prediction</p>

          <div className="mt-1.5 flex items-baseline justify-between gap-2">
            <h3 className="text-2xl font-semibold tracking-tight capitalize">
              {best.class_name}
            </h3>

            <span className="font-mono text-lg font-medium text-primary">
              {(best.confidence * 100).toFixed(2)}%
            </span>
          </div>
        </div>
      </div>

      <div className="p-5">
        <h3 className="mb-5 text-sm font-medium">
          Top 5 predictions
        </h3>

        <div className="space-y-5">
          {scene.predictions.map(prediction => (
            <div key={prediction.class_id}>
              <div className="mb-2 flex items-center justify-between gap-3 text-[13px]">
                <span className="capitalize text-secondary">
                  {prediction.class_name}
                </span>

                <span className="font-mono text-xs">
                  {(prediction.confidence * 100).toFixed(2)}%
                </span>
              </div>

              <div className="h-2 overflow-hidden rounded-full bg-sidebar">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    prediction.rank === 1
                      ? 'bg-primary'
                      : 'bg-[#91B8A8]'
                  }`}
                  style={{
                    width: `${prediction.confidence * 100}%`,
                  }}
                />
              </div>
            </div>
          ))}
        </div>

        <p className="mt-6 text-xs leading-5 text-muted">
          Confidence scores are averaged across the sampled frames
          in this scene.
        </p>
      </div>

      <div className="border-t border-line px-5 py-4">
        <div className="flex items-center justify-between text-xs">
          <span className="text-muted">Classifier</span>
          <span className="font-medium">SceneMLP v{best.version}</span>
        </div>

        <div className="mt-3 flex items-center justify-between text-xs">
          <span className="text-muted">Frames analyzed</span>
          <span className="font-mono">{scene.frame_count}</span>
        </div>
      </div>
    </section>
  )
}
