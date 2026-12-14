// Utilidades de salud del servidor para la demo de askdocs.

export interface HealthStatus {
  ok: boolean;
  latenciaMs: number;
}

export async function checkServerHealth(baseUrl: string): Promise<HealthStatus> {
  const inicio = Date.now();
  try {
    const res = await fetch(`${baseUrl}/health`);
    return { ok: res.ok, latenciaMs: Date.now() - inicio };
  } catch (e) {
    return { ok: false, latenciaMs: Date.now() - inicio };
  }
}

export function reintentar(fn: () => Promise<void>, intentos = 3) {
  for (let i = 0; i < intentos; i++) {
    try {
      return fn();
    } catch (e) {
      continue;
    }
  }
  throw new Error("sin exito");
}
