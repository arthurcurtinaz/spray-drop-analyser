import streamlit as st
import cv2
import numpy as np
import math
import pandas as pd
from PIL import Image
import io

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="GotasLab",
    page_icon="💧",
    layout="wide"
)

LIMITE_GEOMETRIA_INVALIDA_UM = 4000.0

# --- CONFIGURAÇÃO DE PWA PARA INSTALAÇÃO DIRETA ---
pwa_code = """
<link rel="manifest" href="data:application/manifest+json,{
  &quot;name&quot;: &quot;Spray Drop Analyser&quot;,
  &quot;short_name&quot;: &quot;SprayDrop&quot;,
  &quot;start_url&quot;: &quot;.&quot;,
  &quot;display&quot;: &quot;standalone&quot;,
  &quot;background_color&quot;: &quot;#ffffff&quot;,
  &quot;theme_color&quot;: &quot;#0e1117&quot;,
  &quot;icons&quot;: [
    {
      &quot;src&quot;: &quot;https://cdn-icons-png.flaticon.com/512/727/727799.png&quot;,
      &quot;sizes&quot;: &quot;512x512&quot;,
      &quot;type&quot;: &quot;image/png&quot;
    }
  ]
}">
<script>
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('data:text/javascript,self.addEventListener("fetch", function(e) {});');
  }
</script>
"""
st.markdown(pwa_code, unsafe_allow_html=True)


# --- DETECÇÃO AUTOMÁTICA DO CARTÃO (cor amarela + correção de perspectiva) ---

def _ordenar_cantos(pts):
    pts = pts.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1); d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype="float32")  # TL, TR, BR, BL

# Faixas de cor testadas (HSV do OpenCV: H 0-179). Da mais restrita à mais frouxa:
# a mais restrita separa o cartão de gramado/folhas amareladas; as frouxas ajudam em sombra/nublado.
_FAIXAS_AMARELO = [
    ((21, 120, 150), (29, 255, 255)),
    ((22, 110, 100), (32, 255, 255)),
    ((19, 100, 100), (30, 255, 255)),
    ((20,  90,  70), (34, 255, 255)),
    ((18, 110, 110), (40, 255, 255)),
]

def _quatro_cantos(hull):
    per = cv2.arcLength(hull, True)
    for eps in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05):
        q = cv2.approxPolyDP(hull, eps * per, True)
        if len(q) == 4:
            return q.reshape(4, 2).astype("float32")
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype("float32")

def _candidatos_da_faixa(mask, area_img, proporcao_esperada):
    """Objetos da máscara que parecem um cartão. Retorna lista de (ajuste, area, quad, contorno)."""
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    saida = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.03 * area_img:
            continue
        hull = cv2.convexHull(c)
        quad = _quatro_cantos(hull)
        area_hull = cv2.contourArea(hull)
        area_quad = cv2.contourArea(quad.reshape(-1, 1, 2))
        if area_hull < 1 or area_quad < 1:
            continue
        ajuste = min(area_quad, area_hull) / max(area_quad, area_hull)   # 1,0 = o contorno É um quadrilátero
        tl, tr, br, bl = _ordenar_cantos(quad)
        larg = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2.0
        alt = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2.0
        if min(larg, alt) < 1:
            continue
        desvio = abs(max(larg, alt) / min(larg, alt) / proporcao_esperada - 1.0)
        ok_ang = True                       # os 4 ângulos devem ficar perto de 90° (perspectiva distorce pouco)
        for p0, p1, p2 in ((bl, tl, tr), (tl, tr, br), (tr, br, bl), (br, bl, tl)):
            v1, v2 = p0 - p1, p2 - p1
            ang = math.degrees(math.acos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9), -1, 1)))
            if not 55 <= ang <= 125:
                ok_ang = False
        if ajuste < 0.90 or desvio > 0.25 or not ok_ang:
            continue
        saida.append((ajuste, a, quad, c))
    return saida

def _dentro(quad_interno, quad_externo):
    """True se o centro do quadrilátero interno está dentro do externo."""
    centro = tuple(float(v) for v in quad_interno.mean(axis=0))
    return cv2.pointPolygonTest(quad_externo.reshape(-1, 1, 2).astype(np.float32), centro, False) >= 0

def _melhor_candidato(peq, proporcao_esperada):
    """Começa pela faixa de amarelo mais restrita (a que melhor separa o cartão de grama e folhas
    amareladas) e só passa para faixas mais frouxas se ela não achar um cartão, ou se uma faixa
    frouxa achar um quadrilátero que contém o anterior E se ajusta MELHOR a um retângulo.
    Retorna (quad, contorno) em coordenadas da imagem reduzida, ou (None, None)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(peq, (7, 7), 0), cv2.COLOR_BGR2HSV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    area_img = peq.shape[0] * peq.shape[1]
    melhor = None                                   # (ajuste, area, quad, contorno)
    for lo, hi in _FAIXAS_AMARELO:
        mask = cv2.inRange(hsv, lo, hi)
        # fecha os "buracos" das gotas azuis e remove ligações finas com folhas/grama
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        cands = _candidatos_da_faixa(mask, area_img, proporcao_esperada)
        if not cands:
            continue
        cand = max(cands, key=lambda t: t[0] * min(1.0, t[1] / (0.15 * area_img)))
        if melhor is None:
            melhor = cand
        elif cand[1] > melhor[1] and _dentro(melhor[2], cand[2]) and cand[0] > melhor[0] + 0.01:
            melhor = cand
    if melhor is None:
        return None, None
    return melhor[2], melhor[3]

def _refinar_cantos(pts_contorno, quad):
    """Ajusta uma reta robusta a cada lado do cartão (ignora pequenos cortes por reflexo/sombra)
    e recalcula os cantos pela interseção das retas. Se algo parecer estranho, mantém os cantos."""
    q = _ordenar_cantos(quad)
    diag = float(np.linalg.norm(q[2] - q[0]))
    tol = 0.012 * diag
    pts = pts_contorno.reshape(-1, 2).astype(np.float64)
    retas = []
    for i in range(4):
        p0, p1 = q[i].astype(np.float64), q[(i + 1) % 4].astype(np.float64)
        d = p1 - p0; L = np.linalg.norm(d)
        if L < 1:
            return q
        u = d / L; n = np.array([-u[1], u[0]])
        rel = pts - p0
        t = rel @ u / L; dist = np.abs(rel @ n)
        sel = (t > 0.08) & (t < 0.92) & (dist < tol)
        if sel.sum() < 15:
            return q
        vx, vy, x0, y0 = cv2.fitLine(pts[sel].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        retas.append((np.array([x0, y0], np.float64), np.array([vx, vy], np.float64)))
    novos = []
    for i in range(4):
        (a, u1), (b, u2) = retas[i - 1], retas[i]          # lados que se encontram no canto i
        A = np.array([u1, -u2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return q
        t = np.linalg.solve(A, b - a)
        novos.append(a + u1 * t[0])
    novos = np.array(novos, np.float32)
    if np.max(np.linalg.norm(novos - q, axis=1)) > 0.05 * diag:
        return q
    return novos

def detectar_e_retificar(img_bgr, largura_mm=76.0, altura_mm=26.0, margem_mm=0.3):
    """Retorna (imagem_retificada, area_cm2_efetiva) ou (None, None) se não achar o cartão.
    Descarta `margem_mm` em cada borda (evita pixels do fundo); a área efetiva já desconta isso."""
    h, w = img_bgr.shape[:2]
    escala = 1000 / max(h, w)
    peq = cv2.resize(img_bgr, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    quad, contorno = _melhor_candidato(peq, max(largura_mm, altura_mm) / min(largura_mm, altura_mm))
    if quad is None:
        return None, None
    cantos = _refinar_cantos(contorno, quad) / escala        # volta à resolução original
    lado_a = np.linalg.norm(cantos[1] - cantos[0]); lado_b = np.linalg.norm(cantos[3] - cantos[0])
    if lado_a < lado_b:                                     # cartão fotografado na vertical
        cantos = np.roll(cantos, -1, axis=0)
        lado_a, lado_b = lado_b, lado_a
    px_por_mm = lado_a / largura_mm
    W, H = int(round(largura_mm * px_por_mm)), int(round(altura_mm * px_por_mm))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(cantos, dst)
    ret_img = cv2.warpPerspective(img_bgr, M, (W, H), flags=cv2.INTER_CUBIC)
    m = int(round(margem_mm * px_por_mm))
    if m > 0:
        ret_img = ret_img[m:H - m, m:W - m]
    area_cm2 = (largura_mm - 2 * margem_mm) * (altura_mm - 2 * margem_mm) / 100.0
    return ret_img, area_cm2


def preparar_imagem(img_bgr, tentar_detectar, largura_mm=76.0, altura_mm=26.0):
    """Retorna (imagem, status, area_cm2). status: True = cartão detectado e retificado
    (area_cm2 = área efetiva da imagem devolvida), False = detecção tentada e falhou
    (imagem original; area_cm2 = None), None = detecção não solicitada (area_cm2 = None)."""
    if not tentar_detectar:
        return img_bgr, None, None
    retificada, area_cm2 = detectar_e_retificar(img_bgr, largura_mm=max(largura_mm, altura_mm), altura_mm=min(largura_mm, altura_mm))
    if retificada is None:
        return img_bgr, False, None
    return retificada, True, area_cm2


# --- DETALHE POR GOTA E ZOOM EM PIXELS ---
def contar_pixels_contorno(c):
    """Número real de pixels brancos dentro do contorno (inclui os pixels da borda)."""
    x, y, w, h = cv2.boundingRect(c)
    m = np.zeros((h, w), np.uint8)
    cv2.drawContours(m, [c], -1, 255, thickness=-1, offset=(-x, -y))
    return int(cv2.countNonZero(m))


def renderizar_zoom(img_bgr, cx, cy, janela, f_vis, limiar, binarizada, contornos_vis,
                    mostrar_contornos=True, mostrar_grade=True, largura_saida=900):
    """Recorta uma janela da imagem e a amplia SEM suavizar (cada pixel vira um quadrado),
    desenhando os contornos exatamente sobre os pixels.
    cx, cy: centro em coordenadas da imagem PROCESSADA; f_vis: razão processada/visualizada
    (= fator de interpolação por eixo quando se mostra a foto sem interpolação, senão 1)."""
    H, W = img_bgr.shape[:2]
    cx, cy = cx / f_vis, cy / f_vis
    jw, jh = int(min(janela, W)), int(min(janela, H))
    x0 = int(np.clip(round(cx - jw / 2), 0, W - jw))
    y0 = int(np.clip(round(cy - jh / 2), 0, H - jh))
    recorte = img_bgr[y0:y0 + jh, x0:x0 + jw]
    if binarizada:
        g = recorte[:, :, 1]
        recorte = cv2.cvtColor(np.where(g <= limiar, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    escala = max(1, largura_saida // max(jw, jh))
    ampl = cv2.resize(recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_NEAREST)
    if mostrar_grade and escala >= 8:
        ampl[::escala, :, :] = (170, 170, 170)
        ampl[:, ::escala, :] = (170, 170, 170)
    if mostrar_contornos and contornos_vis:
        for c, id_c, status, (bx, by, bw, bh) in contornos_vis:
            # caixa do contorno em coordenadas da imagem visualizada
            if (bx + bw) / f_vis < x0 or bx / f_vis > x0 + jw or (by + bh) / f_vis < y0 or by / f_vis > y0 + jh:
                continue
            pts = ((c.reshape(-1, 2).astype(np.float64) + 0.5) / f_vis - (x0, y0)) * escala
            cor = (0, 200, 0) if status == "contada" else (0, 0, 255)
            cv2.polylines(ampl, [pts.astype(np.int32).reshape(-1, 1, 2)], True, cor, 2 if escala >= 4 else 1)
            if escala >= 6:
                cv2.putText(ampl, str(id_c), (int(pts[:, 0].min()), max(12, int(pts[:, 1].min()) - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1, cv2.LINE_AA)
    return ampl, (x0, y0, jw, jh, escala)


# --- FUNÇÃO AUXILIAR DE INTERPOLAÇÃO ---
def aplicar_interpolacao_bgr(img_bgr, fator_eixo=4):
    """Multiplica cada eixo por fator_eixo (fator_eixo=4 => 16x mais pixels no total)."""
    if fator_eixo > 1:
        return cv2.resize(
            img_bgr,
            (0, 0),
            fx=fator_eixo,
            fy=fator_eixo,
            interpolation=cv2.INTER_CUBIC
        )
    return img_bgr


# --- FUNÇÃO AUXILIAR DE LIMITE ÓTICO / PIXEL ---
def calcular_menor_diametro_pixel_um(area_fisica_cm2, total_pixels_img):
    """Calcula o diâmetro equivalente (µm) correspondente à área de 1 pixel."""
    if area_fisica_cm2 <= 0 or total_pixels_img <= 0:
        return None
    area_total_um2 = area_fisica_cm2 * 100000000.0
    area_por_pixel_um2 = area_total_um2 / total_pixels_img
    return 2.0 * math.sqrt(area_por_pixel_um2 / math.pi)


# --- FUNÇÃO AUXILIAR DE PROCESSAMENTO ---
def processar_imagem_unica(img_bgr, limiar_aplicado, area_fisica_cm2, usar_crivo, diametro_crivo_min, usar_teto, diametro_teto_max, limite_pequena, limite_grande, desenhar_contornos=False, fator_espalhamento=1.0, coletar_detalhes=False, fator_eixo=1):
    altura_px, largura_px, _ = img_bgr.shape
    total_pixels_img = largura_px * altura_px

    # Canal Verde fixo (índice 1 no padrão BGR do OpenCV)
    img_canal = img_bgr[:, :, 1]
    _, img_binaria = cv2.threshold(img_canal, limiar_aplicado, 255, cv2.THRESH_BINARY_INV)

    area_total_um2 = area_fisica_cm2 * 100000000.0
    area_por_pixel_um2 = area_total_um2 / total_pixels_img if total_pixels_img > 0 else 1.0
    menor_diametro_1px_um = calcular_menor_diametro_pixel_um(area_fisica_cm2, total_pixels_img)

    contornos, _ = cv2.findContours(img_binaria, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    total_gotas = 0
    gotas_finas = 0
    gotas_medias = 0
    gotas_grossas = 0
    geometrias_invalidas_excluidas = 0
    soma_area_gotas_px = 0

    diametros_lista = []
    volumes_lista = []
    img_contornos = img_bgr.copy() if desenhar_contornos else None

    detalhes = []        # tabela gota a gota (só se coletar_detalhes)
    contornos_vis = []   # (contorno, nº, situação, caixa) para o zoom
    guardar = coletar_detalhes or desenhar_contornos

    for c in contornos:
        area_px = cv2.contourArea(c)
        situacao = "contada"
        diametro_mancha_um = 0.0
        area_um2 = 0.0
        if area_px > 0:
            area_um2 = area_px * area_por_pixel_um2
            # Diâmetro equivalente da MANCHA no papel (base dos filtros de ruído)
            diametro_mancha_um = 2 * math.sqrt(area_um2 / math.pi)
            if diametro_mancha_um > LIMITE_GEOMETRIA_INVALIDA_UM:
                situacao = f"descartada: geometria inválida (> {LIMITE_GEOMETRIA_INVALIDA_UM:g} µm)"
                geometrias_invalidas_excluidas += 1
            elif usar_crivo and diametro_mancha_um < diametro_crivo_min:
                situacao = "descartada: crivo mínimo"
            elif usar_teto and diametro_mancha_um > diametro_teto_max:
                situacao = "descartada: teto máximo"
        else:
            situacao = "ignorada: contorno sem área (1-2 px)"

        if situacao == "contada":
            # Diâmetro estimado da GOTA = mancha / fator de espalhamento (FE=1: sem correção)
            diametro_um = diametro_mancha_um / fator_espalhamento

            soma_area_gotas_px += area_px
            total_gotas += 1

            volume_gota = (math.pi / 6.0) * (diametro_um ** 3)
            diametros_lista.append(diametro_um)
            volumes_lista.append(volume_gota)

            if diametro_um < limite_pequena:
                gotas_finas += 1
            elif diametro_um > limite_grande:
                gotas_grossas += 1
            else:
                gotas_medias += 1

            if desenhar_contornos:
                cv2.drawContours(img_contornos, [c], -1, (0, 255, 0), 2)

        if guardar:
            id_c = len(contornos_vis) + 1
            contornos_vis.append((c, id_c, situacao, cv2.boundingRect(c)))
            if coletar_detalhes:
                mom = cv2.moments(c)
                if mom["m00"] > 0:
                    cx, cy = mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]
                else:
                    bx, by, bw, bh = cv2.boundingRect(c)
                    cx, cy = bx + bw / 2.0, by + bh / 2.0
                npx = contar_pixels_contorno(c)
                d_pix_um = 2 * math.sqrt(npx * area_por_pixel_um2 / math.pi)
                d_gota = diametro_mancha_um / fator_espalhamento
                detalhes.append({
                    "Gota nº": id_c,
                    "Situação": situacao,
                    "Centro X (px)": round(cx, 1),
                    "Centro Y (px)": round(cy, 1),
                    "Pixels (contagem real)": npx,
                    "Pixels na foto original": round(npx / (fator_eixo ** 2), 2),
                    "Área do contorno (px)": round(area_px, 1),
                    "Área do contorno (µm²)": round(area_um2, 1),
                    "Diâmetro da mancha - área do contorno (µm)": round(diametro_mancha_um, 1),
                    "Diâmetro da mancha - contagem de pixels (µm)": round(d_pix_um, 1),
                    "Diâmetro da gota usado (µm)": round(d_gota, 1),
                    "Volume (µm³)": round((math.pi / 6.0) * d_gota ** 3, 0),
                })

    porcentagem_cobertura = (soma_area_gotas_px / total_pixels_img * 100.0) if total_pixels_img > 0 else 0.0

    d01, dmv, d09, span = 0.0, 0.0, 0.0, 0.0
    pct_vol_deriva = 0.0
    pct_vol_escorrimento = 0.0

    if total_gotas > 0:
        dados_ordenados = sorted(zip(diametros_lista, volumes_lista), key=lambda x: x[0])
        d_arr = np.array([x[0] for x in dados_ordenados])
        v_arr = np.array([x[1] for x in dados_ordenados])

        vol_acumulado = np.cumsum(v_arr)
        vol_total = vol_acumulado[-1]

        if vol_total > 0:
            vol_relativo = vol_acumulado / vol_total
            idx_10 = np.searchsorted(vol_relativo, 0.10)
            idx_50 = np.searchsorted(vol_relativo, 0.50)
            idx_90 = np.searchsorted(vol_relativo, 0.90)

            d01 = d_arr[min(idx_10, len(d_arr) - 1)]
            dmv = d_arr[min(idx_50, len(d_arr) - 1)]
            d09 = d_arr[min(idx_90, len(d_arr) - 1)]

            if dmv > 0:
                span = (d09 - d01) / dmv

            # Cálculo % Volume em gotas < 150 µm (Potencial de Deriva)
            vol_deriva = np.sum(v_arr[d_arr < 150.0])
            pct_vol_deriva = (vol_deriva / vol_total) * 100.0

            # Cálculo % Volume em gotas > 600 µm (Potencial de Escorrimento)
            vol_escorrimento = np.sum(v_arr[d_arr > 600.0])
            pct_vol_escorrimento = (vol_escorrimento / vol_total) * 100.0

    return {
        "total_gotas": total_gotas,
        "geometrias_invalidas_excluidas": geometrias_invalidas_excluidas,
        "densidade": (total_gotas / area_fisica_cm2) if area_fisica_cm2 > 0 else 0.0,   # gotas/cm²
        "cobertura": porcentagem_cobertura,
        "finas": gotas_finas,
        "medias": gotas_medias,
        "grossas": gotas_grossas,
        "d01": d01,
        "dmv": dmv,
        "d09": d09,
        "span": span,
        "pct_vol_deriva": pct_vol_deriva,
        "pct_vol_escorrimento": pct_vol_escorrimento,
        "img_contornos": img_contornos,
        "menor_diametro_1px_um": menor_diametro_1px_um,
        "fator_espalhamento": fator_espalhamento,
        "detalhes": detalhes,
        "contornos_vis": contornos_vis,
        "largura_px": largura_px,
        "altura_px": altura_px,
        "total_pixels_img": total_pixels_img
    }


# --- SEÇÃO DE ZOOM (fragmento: mexer nos controles não reprocessa a imagem inteira) ---
_fragment = st.fragment if hasattr(st, "fragment") else (lambda f: f)

@_fragment
def secao_zoom(img_proc, img_original, res, fator_eixo, limiar_final, tem_detalhes):
    H, W = img_proc.shape[:2]
    c1, c2, c3 = st.columns(3)
    if fator_eixo > 1:
        base = c1.radio("Imagem", ["Processada (interpolada)", "Foto sem interpolação"], key="zoom_base")
    else:
        base = "Processada (interpolada)"
        c1.caption("Interpolação desligada: a imagem processada é a foto original.")
    janela = c2.select_slider("Janela (pixels visíveis por lado)", options=[20, 40, 80, 160, 320, 640], value=80, key="zoom_janela")
    modo = c3.radio("Visualização", ["Colorida", "Binarizada (limiar aplicado)"], key="zoom_modo")
    k1, k2 = st.columns(2)
    mostrar_contornos = k1.checkbox("Mostrar contornos (verde = contada, vermelho = descartada)", value=True, key="zoom_cont")
    mostrar_grade = k2.checkbox("Mostrar grade de pixels", value=True, key="zoom_grade")

    opcoes_alvo = ["Coordenadas"] + (["Gota nº"] if tem_detalhes and res["contornos_vis"] else [])
    alvo = st.radio("Centralizar em", opcoes_alvo, horizontal=True, key="zoom_alvo")
    if alvo == "Gota nº":
        n_max = len(res["contornos_vis"])
        id_sel = st.number_input("Gota nº (veja a tabela acima)", min_value=1, max_value=n_max, value=1, step=1, key="zoom_id")
        det = res["detalhes"][int(id_sel) - 1]
        cx, cy = det["Centro X (px)"], det["Centro Y (px)"]
        st.caption(f"Gota {int(id_sel)}: {det['Pixels (contagem real)']} px | área do contorno {det['Área do contorno (px)']} px | "
                   f"diâmetro da mancha {det['Diâmetro da mancha - área do contorno (µm)']} µm (contorno) / "
                   f"{det['Diâmetro da mancha - contagem de pixels (µm)']} µm (contagem de pixels) | {det['Situação']}")
    else:
        cx = st.slider("Posição X (px)", 0, W - 1, W // 2, key="zoom_x")
        cy = st.slider("Posição Y (px)", 0, H - 1, H // 2, key="zoom_y")

    binarizada = modo.startswith("Binarizada")
    if binarizada and base.startswith("Foto") and fator_eixo > 1:
        st.info("A binarização do app é feita sobre a imagem interpolada; por isso a visualização binarizada usa a imagem processada.")
    if base.startswith("Foto") and fator_eixo > 1 and not binarizada:
        img_vis, f_vis = img_original, float(fator_eixo)
    else:
        img_vis, f_vis = img_proc, 1.0
    ampl, (x0, y0, jw, jh, esc) = renderizar_zoom(
        img_vis, cx, cy, janela, f_vis, limiar_final, binarizada,
        res["contornos_vis"], mostrar_contornos, mostrar_grade)
    st.image(cv2.cvtColor(ampl, cv2.COLOR_BGR2RGB), output_format="PNG")
    st.caption(f"Janela {jw}×{jh} px (x {x0}–{x0 + jw}, y {y0}–{y0 + jh}), ampliada {esc}× sem suavização: cada quadrado é 1 pixel.")


# --- TÍTULO E BARRA LATERAL DO APLICATIVO ---
st.title("💧 Spray Drop Analyser — Análise de Papel Hidrossensível")
limite_pixel_placeholder = st.empty()

modo_app = st.sidebar.radio("🧭 Modo de Operação", ["📊 Análise Individual", "📂 Análise em Lote (Excel)"])

metodo_otsu_lote = None
if modo_app == "📂 Análise em Lote (Excel)":
    metodo_otsu_lote = st.sidebar.radio(
        "🎯 Limiar de Otsu no Lote:",
        [
            "Individual por foto",
            "Global unificado (mesmo p/ todas)"
        ],
        help="Individual: calcula um Otsu para cada imagem. Global: calcula a mediana de Otsu do lote inteiro e aplica o mesmo corte a todas as fotos."
    )

# --- BARRA LATERAL DE CONFIGURAÇÕES GLOBAIS ---
st.sidebar.markdown("---")
st.sidebar.header("⚙️ Parâmetros de Calibração")

tipo_papel = st.sidebar.selectbox(
    "Área Física de Referência",
    ["Papel Padrão (19.75 cm²)", "Amostra Pequena (1.00 cm²)", "Personalizado (largura × altura)"]
)

largura_papel_mm, altura_papel_mm = None, None   # dimensões conhecidas => detecção automática possível
if "Personalizado" in tipo_papel:
    largura_papel_mm = st.sidebar.number_input("Largura do papel (mm)", min_value=10.0, max_value=300.0, value=76.0, step=1.0)
    altura_papel_mm = st.sidebar.number_input("Altura do papel (mm)", min_value=10.0, max_value=300.0, value=26.0, step=1.0)
    area_fisica_cm2 = largura_papel_mm * altura_papel_mm / 100.0
    st.sidebar.caption(f"Área calculada: {area_fisica_cm2:.2f} cm²")
elif "1.00" in tipo_papel:
    area_fisica_cm2 = 1.00
else:
    area_fisica_cm2 = 19.75
    largura_papel_mm, altura_papel_mm = 76.0, 26.0

usar_interp_16x = st.sidebar.checkbox(
    "Interpolação Bicúbica 16x (4x por eixo)",
    value=True,
    help="Multiplica a grade de pixels por 16 (4x na largura e 4x na altura) via interpolação bicúbica antes do Otsu e dos contornos."
)
fator_eixo = 4 if usar_interp_16x else 1

sensibilidade_extra = st.sidebar.slider(
    "Ajuste Fino do Limiar (Offset)",
    min_value=-50,
    max_value=50,
    value=0,
    step=1
)

usar_deteccao = st.sidebar.checkbox(
    "Detectar cartão automaticamente",
    value=True,
    help="Localiza o cartão amarelo na foto, corrige inclinação/perspectiva e recorta, usando a largura e altura do papel escolhido (Papel Padrão 76 × 26 mm, ou Personalizado). Se falhar, a foto é usada como enviada (recorte-a manualmente)."
)
deteccao_ativa = usar_deteccao and (largura_papel_mm is not None)
if usar_deteccao and not deteccao_ativa:
    st.sidebar.caption("A detecção automática precisa das dimensões do papel: use o Papel Padrão ou o Personalizado (largura × altura).")

fator_espalhamento = st.sidebar.number_input(
    "Fator de espalhamento (FE)",
    min_value=1.0, max_value=5.0, value=1.0, step=0.05,
    help="Diâmetro da gota = diâmetro da mancha ÷ FE. Com FE = 1,0 não há correção e os diâmetros (D0.1, DMV, D0.9) correspondem à mancha no papel. O FE depende do papel, da calda e do tamanho da gota."
)
if fator_espalhamento == 1.0:
    st.sidebar.caption("FE = 1,0: diâmetros referem-se à **mancha** no papel.")
else:
    st.sidebar.caption(f"FE = {fator_espalhamento:g}: diâmetros estimados da **gota** (mancha ÷ FE).")

detalhar_gotas = False
if modo_app == "📊 Análise Individual":
    detalhar_gotas = st.sidebar.checkbox(
        "Detalhar gota a gota (pixels e diâmetro)",
        value=False,
        help="Gera uma tabela com o número de pixels, a área e o diâmetro equivalente de cada gota (e das descartadas). Pode ser lento em imagens com muitas gotas. Disponível só na análise individual."
    )

st.sidebar.subheader("📏 Limites de Classificação (µm)")
limite_pequena = st.sidebar.number_input("Limite Máx. p/ Gotas Finas", min_value=50, max_value=300, value=150, step=10)
limite_grande = st.sidebar.number_input("Limite Mín. p/ Gotas Médias/Grossas", min_value=200, max_value=600, value=300, step=10)

st.sidebar.subheader("🧹 Filtros de Ruído (Crivo e Teto)")
usar_crivo = st.sidebar.checkbox("Ativar Crivo Mínimo (Poeira)", value=False)
diametro_crivo_min = 20.0
if usar_crivo:
    diametro_crivo_min = st.sidebar.number_input("Descartar abaixo de (µm):", min_value=1.0, max_value=100.0, value=20.0, step=5.0)

usar_teto = True
diametro_teto_max = st.sidebar.number_input(
    "Teto Máximo — Borrões (µm):",
    min_value=300.0,
    max_value=4000.0,
    value=2000.0,
    step=50.0,
    help="Filtro sempre ativo: descarta manchas com diâmetro equivalente acima do valor informado (entre 300 e 4000 µm)."
)

# Exibe o limite discreto logo abaixo do título
limite_pixel_placeholder.caption(
    f"📐 Limite teórico por pixel (1 px, área {area_fisica_cm2:g} cm²): envie uma foto para calcular"
)


# ==========================================
# MODO 1: ANÁLISE INDIVIDUAL
# ==========================================
if modo_app == "📊 Análise Individual":
    st.write("Faça o upload de uma foto individual para visualizar o limiar calculado (Canal Verde), binarização, contornos e o relatório detalhado.")

    uploaded_file = st.file_uploader("📂 Escolha a foto do papel hidrossensível", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image_pil = Image.open(uploaded_file).convert('RGB')
        img_original = np.array(image_pil)
        img_original = cv2.cvtColor(img_original, cv2.COLOR_RGB2BGR)

        img_original, cartao_ok, area_det = preparar_imagem(img_original, deteccao_ativa, largura_papel_mm, altura_papel_mm)
        area_calc = area_det if cartao_ok else area_fisica_cm2
        if cartao_ok is True:
            st.success(f"✅ Cartão detectado e corrigido automaticamente (área analisada: {area_calc:.2f} cm², com margem de 0,3 mm descartada nas bordas).")
            image_pil = Image.fromarray(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
        elif cartao_ok is False:
            st.warning("⚠️ Cartão não detectado automaticamente. A foto foi usada como enviada: recorte-a deixando só o cartão, senão a calibração fica incorreta.")

        # Aplica interpolação 16x (4x por eixo) antes do Otsu e dos contornos
        img_proc = aplicar_interpolacao_bgr(img_original, fator_eixo=fator_eixo)

        img_canal = img_proc[:, :, 1]
        limiar_otsu, _ = cv2.threshold(img_canal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        limiar_final = int(max(0, min(255, limiar_otsu + sensibilidade_extra)))

        res = processar_imagem_unica(
            img_proc, limiar_final, area_calc,
            usar_crivo, diametro_crivo_min, usar_teto, diametro_teto_max,
            limite_pequena, limite_grande, desenhar_contornos=True,
            fator_espalhamento=fator_espalhamento,
            coletar_detalhes=detalhar_gotas, fator_eixo=fator_eixo
        )

        menor_d_um = res["menor_diametro_1px_um"]
        if menor_d_um is not None:
            modo_px = "16x" if usar_interp_16x else "1x"
            limite_pixel_placeholder.caption(
                f"📐 Menor gota teórica detectável (1 px = {area_calc / res['total_pixels_img'] * 1e8:,.0f} µm² em {res['largura_px']}×{res['altura_px']} px, {modo_px}): **~{menor_d_um:.1f} µm** (diâmetro equivalente)"
            )

        # Layout de Exibição de Imagens
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Imagem Original")
            st.image(image_pil, use_container_width=True)
        with col2:
            st.subheader("Gotas Detectadas")
            img_contornos_rgb = cv2.cvtColor(res["img_contornos"], cv2.COLOR_BGR2RGB)
            st.image(img_contornos_rgb, use_container_width=True)

        st.markdown("---")

        interp_info = "Interpolação 16x ativa (4x por eixo)" if usar_interp_16x else "Resolução original (1x)"
        st.info(f"🔍 **Parâmetros de Binarização (Canal Verde):** Limiar base de Otsu = **{int(limiar_otsu)}** | Limiar Aplicado (com Offset) = **{limiar_final}** | {interp_info}")

        st.subheader("📈 Relatório de Resultados")
        st.caption("Diâmetros: " + ("equivalentes da **mancha** no papel (FE = 1,0)." if fator_espalhamento == 1.0 else f"estimados da **gota** (mancha ÷ FE, FE = {fator_espalhamento:g})."))

        m1, m1b, m2, m3, m4 = st.columns(5)
        m1.metric("Total de Gotas", res["total_gotas"])
        m1b.metric("Densidade (gotas/cm²)", f"{res['densidade']:.1f}",
                   help=f"Total de gotas ÷ área analisada ({area_calc:.2f} cm²).")
        m2.metric("Cobertura", f"{res['cobertura']:.2f}%")
        m3.metric("DMV (D0.5)", f"{res['dmv']:.1f} µm")
        m4.metric("Span", f"{res['span']:.2f}")

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("D0.1", f"{res['d01']:.1f} µm")
        r2.metric("D0.9", f"{res['d09']:.1f} µm")
        r3.metric(f"Finas (<{limite_pequena}µm)", res["finas"])
        r4.metric("Médias", res["medias"])
        r5.metric(f"Grossas (>{limite_grande}µm)", res["grossas"])

        st.markdown("### 📊 Indicador de Homogeneidade (Span)")
        span_proporcao = min(max(res["span"] / 2.0, 0.0), 1.0)
        st.progress(span_proporcao)
        if res["span"] < 1.0:
            st.success("✅ **Homogeneidade Excelente:** Span baixo (< 1.0) indica gotas de tamanhos muito uniformes.")
        elif res["span"] <= 1.5:
            st.warning("⚠️ **Homogeneidade Moderada:** Span entre 1.0 e 1.5.")
        else:
            st.error("❌ **Homogeneidade Baixa:** Span alto (> 1.5) indica alta dispersão de tamanhos de gotas.")

        # --- QUADRO SEPARADO: RISCOS DE PERDA DE CALDA (DERIVA E ESCORRIMENTO) ---
        st.markdown("---")
        with st.container(border=True):
            st.subheader("⚠️ Análise Volumétrica de Risco de Perdas")
            p1, p2 = st.columns(2)

            with p1:
                st.metric(
                    label="💨 Volume em Gotas < 150 µm (Potencial de Deriva)",
                    value=f"{res['pct_vol_deriva']:.2f}%",
                    help="Porcentagem do volume total de calda concentrada em gotas menores que 150 µm, suscetíveis ao arraste pelo vento ou evaporação."
                )
                if res['pct_vol_deriva'] > 15.0:
                    st.caption("🔴 Atenção: Alto percentual de volume sujeito à deriva (> 15%).")
                else:
                    st.caption("🟢 Nível de deriva dentro de limites aceitáveis.")

            with p2:
                st.metric(
                    label="🌊 Volume em Gotas > 600 µm (Potencial de Escorrimento)",
                    value=f"{res['pct_vol_escorrimento']:.2f}%",
                    help="Porcentagem do volume total de calda concentrada em gotas maiores que 600 µm, que tendem a coalescer e escorrer da folha."
                )
                if res['pct_vol_escorrimento'] > 15.0:
                    st.caption("🔴 Atenção: Alto percentual de volume sujeito a escorrimento (> 15%).")
                else:
                    st.caption("🟢 Risco de escorrimento controlado.")

        # --- DETALHE GOTA A GOTA ---
        if detalhar_gotas:
            st.markdown("---")
            st.subheader("🔬 Detalhe gota a gota")
            df_det = pd.DataFrame(res["detalhes"])
            st.caption(
                f"Pixels contados na imagem processada ({'interpolada 16x' if usar_interp_16x else 'resolução original'}); "
                "a coluna 'Pixels na foto original' converte para a foto sem interpolação. "
                "O cálculo do app usa a **área do contorno**, que fica um pouco abaixo da contagem real de pixels (o contorno passa pelo centro dos pixels da borda); "
                "a área verdadeira costuma ficar entre as duas. A coluna de diâmetro por contagem de pixels serve para comparar."
            )
            st.dataframe(df_det, use_container_width=True, height=350)
            buf_det = io.BytesIO()
            with pd.ExcelWriter(buf_det, engine="openpyxl") as writer:
                df_det.to_excel(writer, index=False, sheet_name="Gotas")
            st.download_button("📥 Baixar tabela gota a gota (.xlsx)", data=buf_det.getvalue(),
                               file_name="detalhe_gotas.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        # --- ZOOM EM PIXELS ---
        st.markdown("---")
        with st.expander("🔍 Inspeção em zoom (ver os pixels e os contornos)", expanded=False):
            secao_zoom(img_proc, img_original, res, fator_eixo, limiar_final, detalhar_gotas)

        st.markdown("---")
        extra_info = f" ({res['geometrias_invalidas_excluidas']} excluída(s) nesta análise)" if res["geometrias_invalidas_excluidas"] else ""
        st.caption(f"geometrias maiores que {LIMITE_GEOMETRIA_INVALIDA_UM:g} µm não estão sendo computadas{extra_info}.")


# ==========================================
# MODO 2: ANÁLISE EM LOTE E EXPORTAÇÃO EXCEL
# ==========================================
else:
    st.write("📂 Faça o upload de **várias fotos** de uma vez para processar o lote completo e gerar a planilha detalhada em Excel.")

    uploaded_files = st.file_uploader(
        "Selecione as fotos do papel hidrossensível",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.info(f"📁 {len(uploaded_files)} imagem(ns) na fila de processamento.")

        primeira_pil = Image.open(uploaded_files[0]).convert('RGB')
        primeira_bgr = cv2.cvtColor(np.array(primeira_pil), cv2.COLOR_RGB2BGR)
        primeira_bgr, ok_1a, area_1a = preparar_imagem(primeira_bgr, deteccao_ativa, largura_papel_mm, altura_papel_mm)
        p_h, p_w = primeira_bgr.shape[:2]
        area_ref_1a = area_1a if ok_1a else area_fisica_cm2
        limite_1a_foto = calcular_menor_diametro_pixel_um(area_ref_1a, (p_w * fator_eixo) * (p_h * fator_eixo))
        if limite_1a_foto is not None:
            modo_px = "16x" if usar_interp_16x else "1x"
            limite_pixel_placeholder.caption(
                f"📐 Menor gota teórica (1 px na 1ª foto {p_w * fator_eixo}×{p_h * fator_eixo} px, {modo_px}, {area_ref_1a:g} cm²): **~{limite_1a_foto:.1f} µm** (diâmetro equivalente)"
            )

        if st.button("🚀 Processar Lote e Gerar Excel"):
            resultados_lote = []
            barra_progresso = st.progress(0)
            total_arquivos = len(uploaded_files)

            imagens_carregadas = []
            otsus_individuais = []

            for uploaded_file in uploaded_files:
                image_pil = Image.open(uploaded_file).convert('RGB')
                img_original = np.array(image_pil)
                img_original = cv2.cvtColor(img_original, cv2.COLOR_RGB2BGR)
                img_original, cartao_ok, area_det = preparar_imagem(img_original, deteccao_ativa, largura_papel_mm, altura_papel_mm)
                area_calc = area_det if cartao_ok else area_fisica_cm2

                # Aplica interpolação 16x (4x por eixo) antes do Otsu
                img_proc = aplicar_interpolacao_bgr(img_original, fator_eixo=fator_eixo)

                img_canal = img_proc[:, :, 1]
                limiar_otsu, _ = cv2.threshold(img_canal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                imagens_carregadas.append((uploaded_file.name, img_proc, limiar_otsu, cartao_ok, area_calc))
                otsus_individuais.append(limiar_otsu)

            usar_global = "Global" in metodo_otsu_lote
            otsu_global_calculado = int(np.median(otsus_individuais)) if usar_global else None

            if usar_global:
                limiar_global_final = int(max(0, min(255, otsu_global_calculado + sensibilidade_extra)))
                st.info(f"🌐 **Limiar Global Unificado Calculado:** Otsu Mediano = **{otsu_global_calculado}** | Aplicado a todas (com Offset) = **{limiar_global_final}**")

            for i, (nome_arquivo, img_proc, otsu_ind, cartao_ok, area_calc) in enumerate(imagens_carregadas):
                if usar_global:
                    otsu_base_exibir = otsu_global_calculado
                    limiar_final = limiar_global_final
                else:
                    otsu_base_exibir = int(otsu_ind)
                    limiar_final = int(max(0, min(255, otsu_ind + sensibilidade_extra)))

                res = processar_imagem_unica(
                    img_proc, limiar_final, area_calc,
                    usar_crivo, diametro_crivo_min, usar_teto, diametro_teto_max,
                    limite_pequena, limite_grande, desenhar_contornos=False,
                    fator_espalhamento=fator_espalhamento
                )

                resultados_lote.append({
                    "Arquivo": nome_arquivo,
                    "Cartão detectado": {True: "Sim", False: "Não", None: "—"}[cartao_ok],
                    "Fator de Espalhamento": fator_espalhamento,
                    "Área analisada (cm²)": round(area_calc, 2),
                    "Interpolação": "16x" if usar_interp_16x else "1x",
                    "Menor Gota 1px (µm)": round(res["menor_diametro_1px_um"], 1) if res["menor_diametro_1px_um"] else None,
                    "Modo Limiar": "Global" if usar_global else "Individual",
                    "Limiar Otsu": otsu_base_exibir,
                    "Limiar Usado": limiar_final,
                    "Total Gotas": res["total_gotas"],
                    "Geometrias > 4000µm Excluídas": res["geometrias_invalidas_excluidas"],
                    "Densidade (gotas/cm²)": round(res["densidade"], 1),
                    "Cobertura (%)": round(res["cobertura"], 2),
                    f"Gotas Finas (<{limite_pequena}µm)": res["finas"],
                    "Gotas Médias": res["medias"],
                    f"Gotas Grossas (>{limite_grande}µm)": res["grossas"],
                    "D0.1 (µm)": round(res["d01"], 1),
                    "DMV / D0.5 (µm)": round(res["dmv"], 1),
                    "D0.9 (µm)": round(res["d09"], 1),
                    "Span": round(res["span"], 2),
                    "Vol. < 150µm - Deriva (%)": round(res["pct_vol_deriva"], 2),
                    "Vol. > 600µm - Escorrimento (%)": round(res["pct_vol_escorrimento"], 2)
                })

                barra_progresso.progress((i + 1) / total_arquivos)

            df_resultado = pd.DataFrame(resultados_lote)
            st.success("✅ Lote processado com sucesso!")
            n_falhas = sum(1 for r in resultados_lote if r["Cartão detectado"] == "Não")
            if n_falhas:
                st.warning(f"⚠️ Cartão não detectado em {n_falhas} foto(s) (coluna 'Cartão detectado'). Nelas a calibração presume que a foto já está recortada.")
            st.dataframe(df_resultado, use_container_width=True)

            output = io.BytesIO()
            with pd.ExcelWriter(output, engine='openpyxl') as writer:
                df_resultado.to_excel(writer, index=False, sheet_name='Relatorio_Lote')
            processed_data = output.getvalue()

            st.download_button(
                label="📥 Baixar Planilha Consolidada Completa (.xlsx)",
                data=processed_data,
                file_name="relatorio_lote_gotas_completo.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

            total_inv_lote = sum(r["Geometrias > 4000µm Excluídas"] for r in resultados_lote)
            st.markdown("---")
            extra_lote = f" ({total_inv_lote} excluída(s) no lote)" if total_inv_lote else ""
            st.caption(f"geometrias maiores que {LIMITE_GEOMETRIA_INVALIDA_UM:g} µm não estão sendo computadas{extra_lote}.")
