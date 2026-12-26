import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts'

import type { ModelResult } from '../../services/research'

interface Props {
  models: ModelResult[]
}

export default function ModelComparison({ models }: Props) {
  const data = models.map(model => ({
    name:
      model.architecture === 'SceneMLP'
        ? 'MLP'
        : model.architecture === 'LogisticRegression'
          ? 'Logistic Regression'
          : 'Linear SVM',

    'Top-1 accuracy': Number(
      (model.validation_metrics.accuracy * 100).toFixed(2),
    ),
    'Top-5 accuracy': Number(
      (model.validation_metrics.top5 * 100).toFixed(2),
    ),
    'Macro F1': Number(
      (model.validation_metrics.macro_f1 * 100).toFixed(2),
    ),
  }))

  return (
    <section className="min-w-0 rounded-xl border border-line bg-white p-6">
      <h2 className="text-[17px] font-semibold">
        Model comparison
      </h2>

      <p className="mt-1 text-[13px] text-muted">
        Validation performance across trained classifiers.
      </p>

      <div className="mt-6 flex flex-wrap gap-5 text-xs text-secondary">
        {[
          ['Top-1 accuracy', '#17634D'],
          ['Top-5 accuracy', '#86B8A5'],
          ['Macro F1', '#52677D'],
        ].map(([label, color]) => (
          <div key={label} className="flex items-center gap-2">
            <span
              className="inline-block shrink-0 rounded-sm"
              style={{ backgroundColor: color, width: 10, height: 10 }}
            />
            {label}
          </div>
        ))}
      </div>

      <div className="mt-6" style={{ width: "100%", height: 310, minWidth: 0 }}>
        <ResponsiveContainer width="100%" height={310} minWidth={0}>
          <BarChart
            data={data}
            barGap={6}
            margin={{ top: 8, right: 10, bottom: 8, left: 0 }}
          >
            <CartesianGrid
              stroke="#ECECE8"
              vertical={false}
              strokeDasharray="4 4"
            />

            <XAxis
              dataKey="name"
              axisLine={false}
              tickLine={false}
              tick={{ fontSize: 12 }}
            />

            <YAxis
              domain={[0, 100]}
              tickFormatter={value => `${value}%`}
              axisLine={false}
              tickLine={false}
              tick={{ fontSize: 11 }}
            />

            <Tooltip
              cursor={{ fill: '#F7F7F5' }}
              formatter={value => `${value}%`}
              contentStyle={{
                borderRadius: 10,
                border: '1px solid #E5E5E0',
                fontSize: 13,
              }}
            />

            <Bar
              dataKey="Top-1 accuracy"
              fill="#17634D"
              radius={[4, 4, 0, 0]}
              maxBarSize={42}
            />

            <Bar
              dataKey="Top-5 accuracy"
              fill="#86B8A5"
              radius={[4, 4, 0, 0]}
              maxBarSize={42}
            />

            <Bar
              dataKey="Macro F1"
              fill="#52677D"
              radius={[4, 4, 0, 0]}
              maxBarSize={42}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}
