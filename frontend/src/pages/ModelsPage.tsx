import React, { useMemo, useState } from 'react'
import { Eye, FolderPlus, HardDrive, Play, RefreshCw, Search, Trash2 } from 'lucide-react'
import { api, formatBytes } from '../api'
import { FileBrowserModal } from '../components/FileBrowserModal'
import { EngineId, LocalModel, ModelFolder } from '../types'

interface ModelsPageProps {
  folders: ModelFolder[]
  models: LocalModel[]
  onRefresh: () => Promise<void>
  onLoadInLauncher: (model: LocalModel, preferredEngine?: EngineId) => void
}

export const ModelsPage: React.FC<ModelsPageProps> = ({
  folders,
  models,
  onRefresh,
  onLoadInLauncher,
}) => {
  const [newFolder, setNewFolder] = useState('')
  const [search, setSearch] = useState('')
  const [folderFilter, setFolderFilter] = useState('all')
  const [formatFilter, setFormatFilter] = useState('all')
  const [scanning, setScanning] = useState(false)
  const [folderPickerOpen, setFolderPickerOpen] = useState(false)

  const handleAddFolder = async (pathStr: string) => {
    if (!pathStr.trim()) return
    await api.addFolder(pathStr.trim())
    setNewFolder('')
    await onRefresh()
  }

  const handlePickFolder = () => {
    setFolderPickerOpen(true)
  }

  const handleRescan = async () => {
    setScanning(true)
    try {
      await api.rescanModels()
      await onRefresh()
    } finally {
      setScanning(false)
    }
  }

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase()
    return models.filter((m) => {
      if (folderFilter !== 'all' && m.folder !== folderFilter) return false
      if (formatFilter !== 'all' && m.format !== formatFilter) return false
      if (q && !m.name.toLowerCase().includes(q) && !m.path.toLowerCase().includes(q) && !m.quantization.toLowerCase().includes(q)) {
        return false
      }
      return true
    })
  }, [models, search, folderFilter, formatFilter])

  return (
    <>
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <HardDrive size={16} color="var(--cyan)" />
              Carpetas de modelos locales ({folders.length})
            </h3>
            <p className="section-subtitle">
              Escanea modelos repartidos en múltiples discos y directorios automáticamente.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button className="btn" type="button" onClick={handlePickFolder}>
              <FolderPlus size={15} />
              Añadir carpeta...
            </button>
            <button className="btn btn-primary" type="button" onClick={handleRescan} disabled={scanning}>
              <RefreshCw size={15} />
              {scanning ? 'Escaneando...' : 'Reescanear'}
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', gap: 8, marginBottom: 14 }}>
          <input
            className="input mono"
            placeholder="O pega una ruta de carpeta manualmente (ej: D:\modelos\gguf)..."
            value={newFolder}
            onChange={(e) => setNewFolder(e.target.value)}
            onKeyDown={(e) => e.key === 'Enter' && handleAddFolder(newFolder)}
          />
          <button className="btn" type="button" onClick={() => handleAddFolder(newFolder)}>
            Añadir ruta
          </button>
        </div>

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
          {folders.map((f) => (
            <div key={f.path} className="pill" style={{ gap: 8 }}>
              <strong style={{ color: 'var(--text-primary)' }}>{f.label || f.path}</strong>
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                {f.path}
              </span>
              <button
                type="button"
                title="Quitar carpeta"
                style={{ background: 'none', border: 'none', color: 'var(--rose)', cursor: 'pointer', display: 'flex', padding: 0 }}
                onClick={async () => {
                  await api.removeFolder(f.path)
                  await onRefresh()
                }}
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">Modelos encontrados ({filtered.length})</h3>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <div style={{ position: 'relative', width: 220 }}>
              <Search size={13} style={{ position: 'absolute', left: 10, top: 10, color: 'var(--text-muted)' }} />
              <input
                className="input"
                style={{ paddingLeft: 30 }}
                placeholder="Buscar modelo o quant..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
            <select
              className="select"
              style={{ width: 170 }}
              value={folderFilter}
              onChange={(e) => setFolderFilter(e.target.value)}
            >
              <option value="all">Todas las carpetas</option>
              {Array.from(new Set(models.map((m) => m.folder))).map((fn) => (
                <option key={fn} value={fn}>
                  {fn}
                </option>
              ))}
            </select>
            <select
              className="select"
              style={{ width: 150 }}
              value={formatFilter}
              onChange={(e) => setFormatFilter(e.target.value)}
            >
              <option value="all">Todos los formatos</option>
              <option value="basalt">.basalt</option>
              <option value="gguf">.gguf</option>
              <option value="strata">.strata</option>
              <option value="safetensors">safetensors</option>
              <option value="ollama">ollama</option>
            </select>
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Modelo</th>
                <th>Carpeta</th>
                <th>Formato / Quant</th>
                <th>Tamaño</th>
                <th>Motores compatibles</th>
                <th style={{ textAlign: 'right' }}>Acción</th>
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={6} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 28 }}>
                    No se encontraron modelos con esos filtros. Añade una carpeta o descarga desde Hugging Face.
                  </td>
                </tr>
              ) : (
                filtered.map((m) => (
                  <tr key={m.id}>
                    <td>
                      <div style={{ fontWeight: 600, display: 'flex', alignItems: 'center', gap: 6 }}>
                        {m.name}
                        {m.mmproj_path && (
                          <span className="pill info" style={{ padding: '1px 6px', fontSize: 10.5 }} title={m.mmproj_path}>
                            <Eye size={11} /> Visión
                          </span>
                        )}
                      </div>
                      <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                        {m.path}
                      </div>
                    </td>
                    <td>
                      <span className="pill">{m.folder}</span>
                    </td>
                    <td>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        <span className="pill violet mono">{m.format.toUpperCase()}</span>
                        {m.quantization && <span className="pill ok mono">{m.quantization}</span>}
                        {m.shard_count > 1 && <span className="pill mono">{m.shard_count} shards</span>}
                      </div>
                    </td>
                    <td className="mono">{m.size_bytes > 0 ? formatBytes(m.size_bytes) : 'Registry'}</td>
                    <td>
                      <div className="chip-row">
                        {m.compatible_engines.map((eng) => (
                          <button
                            key={eng}
                            type="button"
                            className="chip"
                            onClick={() => onLoadInLauncher(m, eng)}
                            title={`Cargar con ${eng}`}
                          >
                            {eng}
                          </button>
                        ))}
                      </div>
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        onClick={() => onLoadInLauncher(m, m.compatible_engines[0])}
                      >
                        <Play size={13} />
                        Configurar y Cargar
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>

      <FileBrowserModal
        open={folderPickerOpen}
        mode="folder"
        title="Seleccionar carpeta con modelos locales"
        initialPath={folders[0]?.path || ''}
        onSelect={(chosen) => {
          handleAddFolder(chosen)
        }}
        onClose={() => setFolderPickerOpen(false)}
      />
    </>
  )
}
