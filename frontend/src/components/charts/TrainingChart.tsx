import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from 'recharts'

interface ChartPoint {
  epoch: number
  training: number
  validation?: number
}

interface Props {
  title: string
  description: string
  data: ChartPoint[]
  bestEpoch: number
  percentage?: boolean
  single?: boolean
}

export default function TrainingChart({
  title,
  description,
  data,
  bestEpoch,
  percentage = false,
  single = false,
}: Props) {
  return (
    <section className="min-w-0 rounded-xl border border-line bg-white p-5 md:p-6">
      <h2 className="text-[17px] font-semibold tracking-tight">
        {title}
      </h2>

      <p className="mt-1 text-[13px] text-muted">
        {description}
      </p>

      <div className="mt-5 flex flex-wrap items-center gap-5 text-xs text-secondary">
        <span className="flex items-center gap-2">
          <span
            style={{
              width: 18,
              height: 3,
              background: '#17634D',
            }}
          />
          {single ? 'Learning rate' : 'Training'}
        </span>

        {!single && (
          <span className="flex items-center gap-2">
            <span
              style={{
                width: 18,
                height: 3,
                background: '#647C9B',
              }}
            />
            Validation
          </span>
        )}

        <span className="flex items-center gap-2">
          <span
            style={{
              width: 18,
              borderTop: '2px dashed #B68B47',
            }}
          />
          Best epoch
        </span>
      </div>

      <div
        className="mt-5"
        style={{ width: '100%', height: 280, minWidth: 0 }}
      >
        <ResponsiveContainer width="100%" height={280} minWidth={0}>
          <LineChart
            data={data}
            margin={{ top: 12, right: 16, bottom: 15, left: 0 }}
          >
            <CartesianGrid
              vertical={false}
              stroke="#ECECE8"
              strokeDasharray="4 4"
            />

            <XAxis
              dataKey="epoch"
              axisLine={false}
              tickLine={false}
              tick={{ fontSize: 11, fill: '#6B6B64' }}
              minTickGap={15}
              label={{
                value: 'Epoch',
                position: 'insideBottom',
                offset: -10,
                fontSize: 11,
                fill: '#6B6B64',
              }}
            />

            <YAxis
              domain={['auto', 'auto']}
              axisLine={false}
              tickLine={false}
              width={65}
              tick={{ fontSize: 11, fill: '#6B6B64' }}
              tickFormatter={value =>
                percentage
                  ? `${Number(value).toFixed(1)}%`
                  : single
                    ? Number(value).toExponential(1)
                    : Number(value).toFixed(3)
              }
            />

            <Tooltip
              labelFormatter={label => `Epoch ${label}`}
              formatter={value =>
                percentage
                  ? `${Number(value).toFixed(2)}%`
                  : single
                    ? Number(value).toFixed(7)
                    : Number(value).toFixed(4)
              }
              contentStyle={{
                borderRadius: 10,
                border: '1px solid #E5E5E0',
                fontSize: 13,
              }}
            />

            <ReferenceLine
              x={bestEpoch}
              stroke="#B68B47"
              strokeWidth={1.5}
              strokeDasharray="5 4"
            />

            <Line
              type={single ? 'stepAfter' : 'linear'}
              dataKey="training"
              name={single ? 'Learning rate' : 'Training'}
              stroke="#17634D"
              strokeWidth={2.2}
              dot={false}
              activeDot={{ r: 4 }}
              isAnimationActive={false}
            />

            {!single && (
              <Line
                type="linear"
                dataKey="validation"
                name="Validation"
                stroke="#647C9B"
                strokeWidth={2.2}
                dot={false}
                activeDot={{ r: 4 }}
                isAnimationActive={false}
              />
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  )
}
