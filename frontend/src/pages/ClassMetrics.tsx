import { useEffect, useState } from 'react'

type Report = { names: string[]; matrix: number[][] }
const pct = (n:number) => (100*n).toFixed(2)+'%'
const sum = (a:number[]) => a.reduce((s,n)=>s+n,0)
const count = (n:number) => n.toLocaleString('en-US')

export default function ClassMetrics() {
  const [data,setData] = useState<Report | null>(null)
  const [failed,setFailed] = useState(false)
  const [selected,setSelected] = useState<number | null>(null)
  const [query,setQuery] = useState('')
  const [sort,setSort] = useState('lowest')
  const [filter,setFilter] = useState('')
  useEffect(()=>{
    const controller = new AbortController()
    fetch('/visora-v3-classes.json',{signal:controller.signal,cache:'no-cache'})
      .then(async r=>{
        if(!r.ok) throw Error()
        const d:Report = await r.json()
        if(d.names.length!==365 || d.matrix.length!==365 ||
          d.matrix.some(row=>row.length!==365) || sum(d.matrix.map(sum))!==178010)
          throw Error()
        if(!controller.signal.aborted) setData(d)
      }).catch(()=>{if(!controller.signal.aborted) setFailed(true)})
    return ()=>controller.abort()
  },[])
  if(failed) return <p role="alert">Class report unavailable. Run python -m ml.evaluation.export_class_metrics and refresh.</p>
  if(!data) return <p>Loading test counts…</p>
  const {names,matrix} = data
  const columns = Array<number>(names.length).fill(0)
  matrix.forEach(row=>row.forEach((v,j)=>{columns[j]=(columns[j]??0)+v}))
  const rows = names.map((name,i)=>{
    const row = matrix[i]!
    const n = sum(row), tp = row[i]!, predicted = columns[i]!
    return {name,i,n,tp,recall:tp/n,precision:tp/Math.max(1,predicted),f1:2*tp/(n+predicted)}
  })
  const byRecall = [...rows].sort((a,b)=>a.recall-b.recall)
  const active = rows[selected ?? byRecall[0]!.i]!
  const list = byRecall.filter(r=>r.name.toLowerCase().includes(query.trim().toLowerCase()))
  if(sort==='highest') list.reverse()
  if(sort==='name') list.sort((a,b)=>a.name.localeCompare(b.name))
  const actual = matrix[active.i]!
  const matches = rows.map(r=>({...r,hits:actual[r.i]!}))
    .filter(r=>r.name.toLowerCase().includes(filter.trim().toLowerCase()))
    .sort((a,b)=>b.hits-a.hits)
  const avg = (key:'precision'|'recall'|'f1')=>pct(sum(rows.map(r=>r[key]))/rows.length)
  return (
    <section className="space-y-5 rounded-xl border border-line bg-white p-6">
      <div>
        <h2 className="text-lg font-semibold">Where the model makes mistakes</h2>
        <p className="mt-1 text-sm text-secondary">Held-out images · 365 classes · 102,075 correct · 75,935 incorrect</p>
      </div>
      <div className="grid grid-cols-3 gap-3 rounded-lg bg-primary-soft p-4">
        {(['precision','recall','f1'] as const).map(key=><div key={key}>
          <p className="text-sm text-secondary">Macro {key==='f1'?'F1':key}</p>
          <strong className="text-xl text-primary">{avg(key)}</strong>
        </div>)}
      </div>
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="min-w-0">
          <h3 className="font-semibold">Class recall</h3>
          <p className="mt-1 text-sm text-secondary">Share of actual images classified correctly. Select a row to inspect errors.</p>
          <div className="my-3 flex flex-wrap gap-2">
            <input aria-label="Find actual class" type="search" className="min-w-0 flex-1 rounded border border-line p-2 text-sm" placeholder="Find an actual class" value={query} onChange={e=>setQuery(e.target.value)}/>
            <select aria-label="Sort classes" className="rounded border border-line p-2 text-sm" value={sort} onChange={e=>setSort(e.target.value)}>
              <option value="lowest">Lowest first</option><option value="highest">Highest first</option><option value="name">A–Z</option>
            </select>
          </div>
          <div className="max-h-96 overflow-auto">
            {!list.length && <p>No class matches this search.</p>}
            {list.map(r=><button key={r.i} type="button" aria-pressed={r.i===active.i}
              onClick={()=>{setSelected(r.i);setFilter('')}}
              className="block w-full rounded-lg p-2 text-left text-sm hover:bg-neutral-100 aria-pressed:bg-primary-soft">
              <span className="flex justify-between gap-2"><span>{r.name}</span><strong>{pct(r.recall)}</strong></span>
              <span className="mt-1 block h-1 rounded bg-neutral-100"><span className="block h-1 rounded bg-primary" style={{width:pct(r.recall)}}/></span>
            </button>)}
          </div>
        </div>
        <div className="min-w-0">
          <h3 className="font-semibold">Confusion matrix · actual {active.name}</h3>
          <p className="mt-1 text-sm text-secondary">{count(active.tp)} of {count(active.n)} correct · Precision {pct(active.precision)} · F1 {pct(active.f1)}</p>
          <input aria-label="Find predicted class" type="search" className="my-3 w-full rounded border border-line p-2 text-sm" placeholder="Find a predicted class" value={filter} onChange={e=>setFilter(e.target.value)}/>
          <div className="max-h-96 overflow-auto" key={active.i}>
            <table className="w-full text-left text-sm">
              <thead className="sticky top-0 bg-white"><tr><th className="py-2">Predicted</th><th>Images</th><th>Share</th></tr></thead>
              <tbody>{matches.map(r=><tr key={r.i} className="border-t border-line">
                <td className="py-2">{r.name}{r.i===active.i && <strong className="text-primary"> ✓</strong>}</td>
                <td>{count(r.hits)}</td>
                <td style={{backgroundColor:'rgba('+(r.i===active.i?'16,140,100,':'218,128,34,')+Math.sqrt(r.hits/active.n)*0.4+')'}}>{pct(r.hits/active.n)}</td>
              </tr>)}</tbody>
            </table>
            {!matches.length && <p>No prediction matches this search.</p>}
          </div>
        </div>
      </div>
    </section>
  )
}
