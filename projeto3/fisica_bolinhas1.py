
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

# limites para o cenrto das bolinhas dentro do cilindro, descontando o raio da bolinha para a casca nao atravessar o vidro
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

