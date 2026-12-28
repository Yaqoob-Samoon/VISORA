import { modelName, percentage } from '../services/research'
import type { ResearchModels } from '../services/research'

const series = [
  ['accuracy', 'Top-1', '#16634f'],
  ['top5', 'Top-5', '#85b8a7'],
  ['macro_f1', 'Macro F1', '#52677d'],
] as const

export default function ValidationComparison({models}: Pick<ResearchModels, 'models'>) {
  return (
    <section className="min-w-0 rounded-xl border border-line bg-white p-6">
      <h2 className="text-[17px] font-semibold">Model comparison</h2>
      <p className="mt-1 text-sm text-secondary">Validation scores at each model’s best checkpoint</p>
      <div className="mt-5 flex flex-wrap gap-4 text-xs text-secondary">
        {series.map(([key,label,color])=>(
          <span key={key} className="flex items-center gap-2">
            <span className="h-3 w-3 rounded-sm" style={{backgroundColor:color}}/>{label}
          </span>
        ))}
      </div>
      <div className="mt-5 space-y-5">
        {models.map(model=>{
          const name = model.version === '3.0.0' ? 'Fusion MLP' : modelName(model.architecture)
          return (
            <div key={model.id} className="grid items-center gap-2 sm:grid-cols-[8rem_minmax(0,1fr)]">
              <div className="text-sm font-medium">{name}
                <div className="text-xs text-muted">v{model.version}</div>
              </div>
              <div className="space-y-1">
                {series.map(([key,label,color])=>{
                  const value = model.validation_metrics[key]
                  const formatted = percentage(value)
                  return (
                    <div key={key} className="flex items-center gap-2 text-xs" title={name+' · '+label+' '+formatted}>
                      <span className="sr-only">{label}</span>
                      <div className="h-2.5 flex-1 overflow-hidden rounded bg-neutral-100">
                        <div className="h-full rounded" style={{width:String(100*value)+'%',backgroundColor:color}}/>
                      </div>
                      <span className="w-16 text-right font-mono">{formatted}</span>
                    </div>
                  )
                })}
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
