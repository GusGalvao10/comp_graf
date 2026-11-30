from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np 
import wgpu

# foi necessario importar shape para poder construir o cilindro sem tampa
from shape import Shape

RAIO_INTERNO_POTE: float = 0.62  
RAIO_POTE: float = 0.65           
Y_FUNDO_INTERNO: float = 0.02     
ALTURA_POTE: float = 1.68         

class PoteVidro(Shape):

    def __init__(self, device: wgpu.GPUDevice, n_fatias: int = 48) -> None:
        
        verts: list[tuple[float, float, float]] = []
        norms: list[tuple[float, float, float]] = []
        indices: list[int] = []

        r = RAIO_POTE     
        h = ALTURA_POTE   

        passo = n_fatias + 1

        # Gera dois anéis horizontais: primeiro em y = 0.0 (base), depois em y = h (topo)
        for y in (0.0, h):
            for i in range(n_fatias + 1):
                # angulo variando de 0 até 2*pi ao redor do eixo y
                theta = 2.0 * math.pi * i / n_fatias
                st = math.sin(theta)  # coord de x
                ct = math.cos(theta)  # coord de y

                # casca do cilindro 
                verts.append((r * st, y, r * ct))
                # normal da lateral do cilindro eh horizontal, apontando para fora
                norms.append((st, 0.0, ct))

        for i in range(n_fatias):
            a = i                  
            b = i + 1              
            c = passo + i + 1      
            d = passo + i          
            indices.extend([a, b, c, a, c, d])

        centro = len(verts)
        verts.append((0.0, Y_FUNDO_INTERNO, 0.0))  # centro exato do fundo
        norms.append((0.0, 1.0, 0.0))              # normal apontando para cima y+

        # gera os vértices da borda circular do disco do fundo
        for i in range(n_fatias + 1):
            theta = 2.0 * math.pi * i / n_fatias
            verts.append((r * math.sin(theta), Y_FUNDO_INTERNO, r * math.cos(theta)))
            norms.append((0.0, 1.0, 0.0))  

        #conecta o centro aos pares consecutivos da borda em sentido CCW visto de cima y+
        for i in range(n_fatias):
            indices.extend([centro, centro + 1 + i, centro + 2 + i])

        
        self.nind: int = len(indices)

        
        self.coord_vbo: wgpu.GPUBuffer = device.create_buffer_with_data(
            data=np.array(verts, dtype="float32").ravel(),
            usage=wgpu.BufferUsage.VERTEX,
        )
        self.normal_vbo: wgpu.GPUBuffer = device.create_buffer_with_data(
            data=np.array(norms, dtype="float32").ravel(),
            usage=wgpu.BufferUsage.VERTEX,
        )
        self.ibo: wgpu.GPUBuffer = device.create_buffer_with_data(
            data=np.array(indices, dtype="uint32"),
            usage=wgpu.BufferUsage.INDEX,
        )

    def draw(self, st: State) -> None:
        
        first_instance = st.get_shader().commit_matrix(st)
        st.render_pass.set_vertex_buffer(0, self.coord_vbo)
        st.render_pass.set_vertex_buffer(1, self.normal_vbo)
        st.render_pass.set_index_buffer(self.ibo, wgpu.IndexFormat.uint32)
        st.render_pass.draw_indexed(self.nind, 1, 0, 0, first_instance)
