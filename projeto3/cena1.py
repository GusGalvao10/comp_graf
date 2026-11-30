from __future__ import annotations

from dataclasses import dataclass

import wgpu


from cube import Cube
from node import Node
from phongmaterial import PhongMaterial
from pipeline import Pipeline
from scene import Scene
from shader import Shader
from skybox import SkyBox, SkyBoxTransform
from sphere import Sphere
from textureset import TextureSet
from transform import Transform


from fisica_bolinhas import N_BOLINHAS, SimulacaoBolinhasEngine
from geometria import PoteVidro

@dataclass
class CenaProjeto3:

    scene: Scene                       # grafo principal
    shadow_scene: Scene                # sombras 
    raiz_sombras: Node                 # raiz da passada das sombras 
    no_skybox: Node                    
    no_grupo_base: Node               
    no_grupo_gudes: Node               # nó das 50 bolinhas de gude 
    no_pote_tras: Node                 
    no_pote_frente: Node               
    fisica: SimulacaoBolinhasEngine    # motor fisico na CPU (usei a tecla "r" para iniciar a animação)
