from __future__ import annotations
import math
from typing import TYPE_CHECKING
import numpy as np
from engine import Engine

from geometria import ALTURA_POTE, RAIO_INTERNO_POTE, Y_FUNDO_INTERNO

if TYPE_CHECKING:
    from transform import Transform


N_BOLINHAS: int = 50
RAIO_BOLINHA: float = 0.115
DIAMETRO_BOLINHA: float = 2.0 * RAIO_BOLINHA
GRAVIDADE_Y: float = -10.5

# limites para o centro das bolinhas dentro do cilindro, descontando o raio para a casca nao atravessar o vidro
RAIO_MAX_CENTRO: float = RAIO_INTERNO_POTE - RAIO_BOLINHA
Y_MIN_CENTRO: float = Y_FUNDO_INTERNO + RAIO_BOLINHA

# parametros de elasticidade
SUBPASSOS: int = 4
ITER_COLISAO: int = 5
AMORTECIMENTO_AR: float = 0.9994
RESTITUICAO_FUNDO: float = 0.78     # conserva 78% da velocidade vertical ao quicar no fundo
RESTITUICAO_PAREDE: float = 0.74    # conserva 74% da velocidade radial ao bater na parede
RESTITUICAO_BOLA: float = 0.70      # elasticidade da colisão entre duas bolinhas de gude
ATRITO_FUNDO: float = 0.985         # desacelera levemente o rolamento no fundo do pote
VEL_LIMIAR_QUIQUE: float = 0.0020   # limiar para bolinha não tremer


class SimulacaoBolinhasEngine(Engine):

    def __init__(self, transforms_bolinhas: list[Transform]) -> None:
        if len(transforms_bolinhas) != N_BOLINHAS:
            raise ValueError(f"Esperados {N_BOLINHAS} transforms de bolinhas.")

        self.transforms = transforms_bolinhas
        # posicoes atuais e anteriores (usadas no Verlet)
        self.pos = np.zeros((N_BOLINHAS, 3), dtype=np.float64)
        self.prev = np.zeros((N_BOLINHAS, 3), dtype=np.float64)
        self._rng = np.random.default_rng(2026)

        self.derramar()

    def derramar(self) -> None:
        # posiciona as bolinhas em camadas acima da boca do pote
        y_base = ALTURA_POTE + 0.18
        passo_y = DIAMETRO_BOLINHA * 1.20
        raio_anel = DIAMETRO_BOLINHA * 1.24

        for i in range(N_BOLINHAS):
            camada = i // 7
            slot = i % 7
            desvio_ang = camada * 0.65 + self._rng.uniform(-0.22, 0.22)

            if slot == 0:
                x = self._rng.uniform(-0.04, 0.04)
                z = self._rng.uniform(-0.04, 0.04)
            else:
                ang = (slot - 1) * (2.0 * math.pi / 6.0) + desvio_ang
                r_local = raio_anel + self._rng.uniform(-0.03, 0.08)
                x = r_local * math.cos(ang)
                z = r_local * math.sin(ang)

            dist_xz = math.hypot(x, z)
            if dist_xz > RAIO_MAX_CENTRO - 0.03:
                escala = (RAIO_MAX_CENTRO - 0.03) / dist_xz
                x *= escala
                z *= escala

            y = y_base + camada * passo_y + self._rng.uniform(-0.03, 0.03)
            self.pos[i] = (x, y, z)

            # pequeno empurrao aleatorio para espalhar durante a queda
            vx_ini = self._rng.uniform(-0.006, 0.006)
            vz_ini = self._rng.uniform(-0.006, 0.006)
            self.prev[i] = (x - vx_ini, y, z - vz_ini)

        self.sincronizar_transforms()

    def update(self, dt: float) -> None:
        if dt <= 0.0:
            return

        # limita dt para a fisica nao explodir se a janela travar
        dt_seguro = min(dt, 1.0 / 30.0)
        h = dt_seguro / SUBPASSOS
        g_h2 = GRAVIDADE_Y * h * h

        n = N_BOLINHAS
        pos = self.pos
        prev = self.prev
        diam = DIAMETRO_BOLINHA
        diam2 = diam * diam
        rmax = RAIO_MAX_CENTRO
        rmax2 = rmax * rmax

        for _ in range(SUBPASSOS):
            # integracao de Verlet
            for i in range(n):
                px, py, pz = pos[i, 0], pos[i, 1], pos[i, 2]
                vx = (px - prev[i, 0]) * AMORTECIMENTO_AR
                vy = (py - prev[i, 1]) * AMORTECIMENTO_AR
                vz = (pz - prev[i, 2]) * AMORTECIMENTO_AR

                prev[i, 0], prev[i, 1], prev[i, 2] = px, py, pz
                pos[i, 0] = px + vx
                pos[i, 1] = py + vy + g_h2
                pos[i, 2] = pz + vz

            # resolucao de colisoes
            for it in range(ITER_COLISAO):
                aplicar_quique = (it == 0)

                # colisao de bolinha com bolinha
                for i in range(n - 1):
                    xi, yi, zi = pos[i, 0], pos[i, 1], pos[i, 2]
                    for j in range(i + 1, n):
                        dx = pos[j, 0] - xi
                        dy = pos[j, 1] - yi
                        dz = pos[j, 2] - zi
                        dist2 = dx * dx + dy * dy + dz * dz

                        if dist2 < diam2:
                            if dist2 > 1e-12:
                                dist = math.sqrt(dist2)
                                nx, ny, nz = dx / dist, dy / dist, dz / dist
                                metade = 0.5 * (diam - dist)
                            else:
                                nx, ny, nz = 0.0, 1.0, 0.0
                                metade = 0.5 * diam

                            vix = xi - prev[i, 0]
                            viy = yi - prev[i, 1]
                            viz = zi - prev[i, 2]
                            vjx = pos[j, 0] - prev[j, 0]
                            vjy = pos[j, 1] - prev[j, 1]
                            vjz = pos[j, 2] - prev[j, 2]

                            # separa as bolinhas metade para cada lado
                            cx, cy, cz = nx * metade, ny * metade, nz * metade
                            xi -= cx
                            yi -= cy
                            zi -= cz
                            pos[j, 0] += cx
                            pos[j, 1] += cy
                            pos[j, 2] += cz

                            vn = (vjx - vix) * nx + (vjy - viy) * ny + (vjz - viz) * nz
                            if aplicar_quique and vn < -VEL_LIMIAR_QUIQUE:
                                imp = -0.5 * (1.0 + RESTITUICAO_BOLA) * vn
                                vix_novo = vix - imp * nx
                                viy_novo = viy - imp * ny
                                viz_novo = viz - imp * nz
                                vjx_novo = vjx + imp * nx
                                vjy_novo = vjy + imp * ny
                                vjz_novo = vjz + imp * nz
                                prev[i, 0] = xi - vix_novo
                                prev[i, 1] = yi - viy_novo
                                prev[i, 2] = zi - viz_novo
                                prev[j, 0] = pos[j, 0] - vjx_novo
                                prev[j, 1] = pos[j, 1] - vjy_novo
                                prev[j, 2] = pos[j, 2] - vjz_novo
                            else:
                                prev[i, 0] -= cx * 0.5
                                prev[i, 1] -= cy * 0.5
                                prev[i, 2] -= cz * 0.5
                                prev[j, 0] += cx * 0.5
                                prev[j, 1] += cy * 0.5
                                prev[j, 2] += cz * 0.5

                    pos[i, 0], pos[i, 1], pos[i, 2] = xi, yi, zi

                # colisao com o fundo e a parede do pote
                for i in range(n):
                    x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]

                    if y < Y_MIN_CENTRO:
                        vx = x - prev[i, 0]
                        vy = y - prev[i, 1]
                        vz = z - prev[i, 2]
                        y = Y_MIN_CENTRO

                        if aplicar_quique and vy < -VEL_LIMIAR_QUIQUE:
                            vy_quique = -vy * RESTITUICAO_FUNDO
                            prev[i, 1] = y - vy_quique
                        elif vy < 0.0:
                            prev[i, 1] = y

                        prev[i, 0] = x - vx * ATRITO_FUNDO
                        prev[i, 2] = z - vz * ATRITO_FUNDO

                    dist_xz2 = x * x + z * z
                    if dist_xz2 > rmax2:
                        vx = x - prev[i, 0]
                        vz = z - prev[i, 2]
                        dist_xz = math.sqrt(dist_xz2)
                        nx = x / dist_xz
                        nz = z / dist_xz
                        x = nx * rmax
                        z = nz * rmax

                        vr = vx * nx + vz * nz
                        if aplicar_quique and vr > VEL_LIMIAR_QUIQUE:
                            fator = (1.0 + RESTITUICAO_PAREDE) * vr
                            vx_novo = vx - fator * nx
                            vz_novo = vz - fator * nz
                            prev[i, 0] = x - vx_novo
                            prev[i, 2] = z - vz_novo
                        else:
                            prev[i, 0] = x - (vx - max(0.0, vr) * nx)
                            prev[i, 2] = z - (vz - max(0.0, vr) * nz)

                    pos[i, 0], pos[i, 1], pos[i, 2] = x, y, z

        self.sincronizar_transforms()

    def sincronizar_transforms(self) -> None:
        # copia as posicoes da fisica para os transforms do grafo de cena
        r = RAIO_BOLINHA
        for i in range(N_BOLINHAS):
            trf = self.transforms[i]
            trf.load_identity()
            trf.translate(float(self.pos[i, 0]), float(self.pos[i, 1]), float(self.pos[i, 2]))
            trf.scale(r, r, r)
