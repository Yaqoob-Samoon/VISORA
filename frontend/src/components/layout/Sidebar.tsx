import { Database } from 'lucide-react'
import { FlaskConical } from 'lucide-react'
import { ChartNoAxesCombined } from 'lucide-react'
import {
  Library,
  Search,
  History,
  Film,
  X,
} from 'lucide-react'

import { NavLink } from 'react-router-dom'

interface Props {
  open: boolean
  onClose: () => void
}

const navigation = [
  { label: 'Video library', icon: Library, path: '/' },
  { label: 'Search', icon: Search, path: '/search' },
  { label: 'History', icon: History, path: '/history' },
]

export default function Sidebar({ open, onClose }: Props) {
  return (
    <>
      {open && (
        <button
          aria-label="Close navigation"
          className="fixed inset-0 z-30 bg-black/20 lg:hidden"
          onClick={onClose}
        />
      )}

      <aside
        className={`
          fixed inset-y-0 left-0 z-40 w-56
          border-r border-line bg-sidebar
          flex flex-col transition-transform duration-200
          ${open ? 'translate-x-0' : '-translate-x-full'}
          lg:translate-x-0
        `}
      >
        <div className="flex h-20 items-center justify-between px-6">
          <div className="flex items-center gap-2.5">
            <Film size={23} className="text-primary" />
            <span className="text-xl font-bold tracking-tight">
              VISORA
            </span>
          </div>

          <button
            className="lg:hidden"
            onClick={onClose}
            aria-label="Close sidebar"
          >
            <X size={20} />
          </button>
        </div>

        <nav className="px-3">
          <p className="mb-3 px-3 pt-3 text-[11px] font-semibold uppercase tracking-widest text-muted">
            Workspace
          </p>

          <div className="space-y-1">
            {navigation.map(({ label, icon: Icon, path }) => (
              <NavLink
                key={path}
                to={path}
                end={path === '/'}
                onClick={onClose}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2.5
                   text-[14px] font-medium transition-colors ${
                     isActive
                       ? 'bg-primary-soft text-primary'
                       : 'text-secondary hover:bg-black/5 hover:text-ink'
                   }`
                }
              >
                <Icon size={18} strokeWidth={1.7} />
                {label}
              </NavLink>
            ))}
          </div>

          <p className="mb-3 mt-8 px-3 text-[11px] font-semibold uppercase tracking-widest text-muted">
            Research
          </p>

          <NavLink
            to="/performance"
            onClick={onClose}
            className={({ isActive }) =>
              `flex items-center gap-3 rounded-lg px-3 py-2.5
               text-[14px] font-medium transition-colors ${
                 isActive
                   ? 'bg-primary-soft text-primary'
                   : 'text-secondary hover:bg-black/5 hover:text-ink'
               }`
            }
          >
            <ChartNoAxesCombined size={18} strokeWidth={1.7} />
            Model performance
          </NavLink>


          <NavLink
            to="/experiments"
            onClick={onClose}
            className={({ isActive }) =>
              `mt-1 flex items-center gap-3 rounded-lg px-3 py-2.5
               text-[14px] font-medium transition-colors ${
                 isActive
                   ? 'bg-primary-soft text-primary'
                   : 'text-secondary hover:bg-black/5 hover:text-ink'
               }`
            }
          >
            <FlaskConical size={18} strokeWidth={1.7} />
            Experiments
          </NavLink>

          <NavLink
            to="/dataset"
            onClick={onClose}
            className={({ isActive }) =>
              `mt-1 flex items-center gap-3 rounded-lg px-3 py-2.5
               text-[14px] font-medium transition-colors ${
                 isActive
                   ? 'bg-primary-soft text-primary'
                   : 'text-secondary hover:bg-black/5 hover:text-ink'
               }`
            }
          >
            <Database size={18} strokeWidth={1.7} />
            Dataset explorer
          </NavLink>

        </nav>

        <div className="mt-auto border-t border-line px-6 py-5">
          <p className="text-[13px] font-medium">Local workspace</p>
          <p className="mt-1 text-xs text-muted">
            Video intelligence
          </p>
        </div>
      </aside>
    </>
  )
}
