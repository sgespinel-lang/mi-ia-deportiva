import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import poisson
from supabase import create_client, Client
import datetime

# --- CONFIGURACIÓN DE BASE DE DATOS ---
URL = "https://rjstcovzobuhidcrjwnl.supabase.co"
KEY = "sb_publishable_sJYnOIo-uvFRFKZw_v_AHA_2PyoIvHq"
supabase: Client = create_client(URL, KEY)

# --- MEMORIA DE LA IA ---
if 'peso_xg' not in st.session_state: st.session_state.peso_xg = 0.40
if 'peso_tiros' not in st.session_state: st.session_state.peso_tiros = 0.25
if 'peso_posesion' not in st.session_state: st.session_state.peso_posesion = 0.15
if 'mostrar_resultados' not in st.session_state: st.session_state.mostrar_resultados = False

# --- MOTOR DE INTELIGENCIA MEJORADO (DINÁMICO LOCAL/VISITANTE) ---
def motor_ia_avanzado(df_L, df_V, prom_liga):
    if pd.isna(prom_liga) or prom_liga <= 0: prom_liga = 1.35 

    def calcular_fuerza_especifica(df):
        """Calcula el poder ofensivo basado en estadísticas clave de un DataFrame específico"""
        if df.empty: return 0.0
        xg_f = np.nan_to_num(df['xg'].mean())
        goles_f = np.nan_to_num(df['goles'].mean())
        tiros_t = np.nan_to_num(df['tiros'].mean())
        tiros_a = np.nan_to_num(df['tiros_arco'].mean())
        pos_media = np.nan_to_num(df['posesion'].mean())
        
        pos_f = pos_media / 50.0 if pos_media > 0 else 1.0
        
        # Fórmula: xG + Goles + Tiros al Arco + (Tiros Totales * 0.05) + Control de Posesión
        poder = (xg_f * st.session_state.peso_xg) + \
                (goles_f * 0.20) + \
                (tiros_a * st.session_state.peso_tiros) + \
                (tiros_t * 0.05) + \
                (pos_f * st.session_state.peso_posesion)
        return poder

    def analizar_equipo(df_historial, df_defensa_rival, es_local=True):
        # 1. Calculamos el poder promedio general del equipo
        poder_general = calcular_fuerza_especifica(df_historial)
        
        # 2. Filtramos solo los partidos en la condición que juega hoy
        condicion = 'local' if es_local else 'visitante'
        df_condicion = df_historial[df_historial['local_visitante'] == condicion]
        
        # 3. Calculamos el multiplicador (Ratio de Localía/Visita)
        if not df_condicion.empty and len(df_condicion) >= 1:
            poder_condicion = calcular_fuerza_especifica(df_condicion)
            ratio_condicion = poder_condicion / poder_general if poder_general > 0 else 1.0
        else:
            ratio_condicion = 1.0 # Si no hay historial en esta condición, no alteramos
            
        # 4. Evaluamos la defensa del rival general
        xg_c_rival = np.nan_to_num(df_defensa_rival['xg_rival'].mean())
        goles_c_rival = np.nan_to_num(df_defensa_rival['goles_recibidos'].mean())
        
        vulnerabilidad = ((xg_c_rival + goles_c_rival) / 2) / prom_liga
        vulnerabilidad = np.clip(vulnerabilidad, 0.5, 2.5) # Límites de seguridad

        # 5. Goles Esperados = Poder Base * Factor de Condición * Vulnerabilidad Rival
        goles_esperados = max((poder_general * ratio_condicion * vulnerabilidad), 0.1)
        return goles_esperados

    # Analizamos las expectativas proyectando la localía correcta
    exp_L = analizar_equipo(df_L, df_V, es_local=True)
    exp_V = analizar_equipo(df_V, df_L, es_local=False)
    
    # Distribución de Poisson para probabilidades
    m = np.outer(poisson.pmf(range(8), exp_L), poisson.pmf(range(8), exp_V))
    
    prob_o25 = 1 - (m[0,0] + m[0,1] + m[0,2] + m[1,0] + m[1,1] + m[2,0])
    gana_L, empate, gana_V = np.sum(np.tril(m, -1)), np.sum(np.diag(m)), np.sum(np.triu(m, 1))
    
    return exp_L, exp_V, prob_o25, gana_L, empate, gana_V

# --- INTERFAZ DE USUARIO ---
st.set_page_config(layout="wide", page_title="IA Predictiva Pro")
st.markdown("""<style>.stButton>button { width: 100%; border-radius: 8px; font-weight: bold; height: 3em; }</style>""", unsafe_allow_html=True)

# Validación inicial de BD
try:
    df_eq = pd.DataFrame(supabase.table("equipos").select("*").execute().data)
    if df_eq.empty:
        st.warning("⚠️ No hay equipos en la BD.")
        st.stop()
except Exception as e:
    st.error(f"Error de conexión inicial con Supabase: {e}")
    st.stop()

# --- PESTAÑAS ---
t1, t2, t3 = st.tabs(["🚀 PRONÓSTICO IA", "📥 CARGAR ESTADÍSTICAS", "🧠 CEREBRO IA (APRENDIZAJE)"])

# ----------------- T1: PRONÓSTICO -----------------
with t1:
    st.subheader("Motor de Predicción Avanzado (Sensible al Factor Campo)")
    c1, c2, c3 = st.columns(3)
    with c1: liga_sel = st.selectbox("Liga", df_eq['liga'].unique())
    with c2: loc = st.selectbox("Local", df_eq[df_eq['liga']==liga_sel]['nombre'])
    with c3: vis = st.selectbox("Visitante", df_eq[df_eq['liga']==liga_sel]['nombre'], index=1 if len(df_eq[df_eq['liga']==liga_sel])>1 else 0)
    
    st.write("") 
    
    if st.button("CALCULAR PROBABILIDADES", type="primary"):
        st.session_state.mostrar_resultados = True

    if st.session_state.mostrar_resultados:
        if loc == vis:
            st.error("❌ Equipos distintos por favor.")
        else:
            id_l = int(df_eq[df_eq['nombre']==loc]['id_equipo'].values[0])
            id_v = int(df_eq[df_eq['nombre']==vis]['id_equipo'].values[0])
            
            h_l = pd.DataFrame(supabase.table("estadisticas_equipo").select("*").eq("equipo_id", id_l).execute().data)
            h_v = pd.DataFrame(supabase.table("estadisticas_equipo").select("*").eq("equipo_id", id_v).execute().data)
            
            data_liga = supabase.table("estadisticas_equipo").select("goles").eq("liga", liga_sel).execute().data
            p_l = pd.DataFrame(data_liga)['goles'].mean() if data_liga else 1.35

            if h_l.empty or h_v.empty:
                st.error(f"❌ Falta información. Ingresa al menos 1 partido para **{loc if h_l.empty else vis}** en 'Cargar Estadísticas'.")
            else:
                eL, eV, o25, gL, emp, gV = motor_ia_avanzado(h_l, h_v, p_l)
                
                st.divider()
                r1, r2, r3, r4 = st.columns(4)
                r1.metric(f"Proyección {loc} (Local)", f"{eL:.2f} goles")
                r2.metric(f"Proyección {vis} (Visita)", f"{eV:.2f} goles")
                r3.metric("Over 2.5", f"{o25:.1%}")
                r4.metric("Prob. Empate", f"{emp:.1%}")
                
                st.bar_chart(pd.DataFrame({'Probabilidad': [gL, emp, gV]}, index=[loc, 'Empate', vis]))

                st.write("### 💾 Guardar Resultados")
                prob_btts = (1 - poisson.pmf(0, eL)) * (1 - poisson.pmf(0, eV))
                
                if st.button("Guardar en Base de Datos"):
                    data_predicciones = {
                        "id_local": int(id_l),
                        "id_visitante": int(id_v),
                        "prob_goles_local": float(eL),
                        "prob_goles_visitante": float(eV),
                        "prob_btts": float(prob_btts),
                        "prob_over_2_5": float(o25),
                        "confianza": float(0.85),
                        "fecha_prediccion": str(datetime.date.today())
                    }
                    
                    data_registro = {
                        "fecha": str(datetime.date.today()), 
                        "local": str(loc),                 
                        "visitante": str(vis),             
                        "pred_l": float(eL), 
                        "pred_v": float(eV), 
                        "estado": "Pendiente"
                    }
                    
                    try:
                        supabase.table("predicciones").insert(data_predicciones).execute()
                        st.success("✅ Guardado en tabla `predicciones` con éxito.")
                    except Exception as e:
                        st.error(f"❌ Falló el guardado en `predicciones`. Error: {e}")

                    try:    
                        supabase.table("registro_predicciones").insert(data_registro).execute()
                        st.success("✅ Guardado en tabla `registro_predicciones` (Cerebro IA) con éxito.")
                    except Exception as e:
                        st.error(f"❌ Falló el guardado en `registro_predicciones`. Error: {e}")

# ----------------- T2: CARGAR ESTADÍSTICAS -----------------
with t2:
    st.subheader("Alimentar Base de Datos")
    with st.form("registro_simetrico", clear_on_submit=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1: eq_in = st.selectbox("Equipo", df_eq['nombre'])
        with f2: riv_in = st.selectbox("Rival", df_eq['nombre'])
        with f3: fec_in = st.date_input("Fecha", datetime.date.today())
        with f4: temp_in = st.text_input("Temporada", "2025-2026")

        f2_1, f2_2, f2_3, f2_4 = st.columns(4)
        with f2_1: gf = st.number_input("Goles Favor", 0)
        with f2_2: gc = st.number_input("Goles Contra", 0)
        with f2_3: xf = st.number_input("xG Favor", 0.0, step=0.1)
        with f2_4: xc = st.number_input("xG Contra", 0.0, step=0.1)

        f3_1, f3_2, f3_3, f3_4 = st.columns(4)
        with f3_1: tt = st.number_input("Tiros Totales", 0)
        with f3_2: ta = st.number_input("Tiros al Arco", 0)
        with f3_3: cr = st.number_input("Córners Favor", 0)
        with f3_4: ps = st.number_input("Posesión %", 50)

        cond_in = st.radio("Condición", ["local", "visitante"], horizontal=True)
        
        if st.form_submit_button("GUARDAR ESTADÍSTICAS"):
            if eq_in == riv_in:
                st.error("❌ Equipo y rival deben ser distintos.")
            else:
                data_ins = {
                    "equipo_id": int(df_eq[df_eq['nombre']==eq_in]['id_equipo'].values[0]),
                    "fecha": str(fec_in), "temporada": str(temp_in), "goles": int(gf), "goles_recibidos": int(gc),
                    "xg": float(xf), "xg_rival": float(xc), "tiros": int(tt), "tiros_arco": int(ta),
                    "corners": int(cr), "posesion": float(ps), "local_visitante": str(cond_in), "rival": str(riv_in),
                    "liga": str(df_eq[df_eq['nombre']==eq_in]['liga'].values[0])
                }
                try:
                    supabase.table("estadisticas_equipo").insert(data_ins).execute()
                    st.success("✅ Estadísticas guardadas correctamente.")
                except Exception as e:
                    st.error(f"❌ Error al guardar estadísticas: {e}")

# ----------------- T3: CEREBRO IA (APRENDIZAJE) -----------------
with t3:
    st.header("🧠 Entrenamiento y Calibración del Modelo")
    
    try:
        pendientes = supabase.table("registro_predicciones").select("*").eq("estado", "Pendiente").execute().data
        if not pendientes:
            st.success("✨ ¡La IA está al día! No hay partidos pendientes.")
        else:
            for p in pendientes:
                with st.expander(f"⚽ {p['local']} vs {p['visitante']} (Pronosticó: {p['pred_l']:.1f} a {p['pred_v']:.1f})"):
                    col1, col2, col3 = st.columns([1,1,2])
                    with col1: real_l = st.number_input("Goles reales Local", 0, key=f"rl_{p['id']}")
                    with col2: real_v = st.number_input("Goles reales Visit", 0, key=f"rv_{p['id']}")
                    with col3:
                        st.write("") 
                        st.write("")
                        if st.button("Calibrar IA con este resultado", key=f"btn_{p['id']}"):
                            try:
                                supabase.table("registro_predicciones").update({
                                    "real_l": int(real_l), "real_v": int(real_v), "estado": "Completado"
                                }).eq("id", p['id']).execute()
                                
                                error_total = ((real_l - p['pred_l']) + (real_v - p['pred_v'])) / 2
                                if error_total > 0.8: 
                                    st.session_state.peso_tiros += 0.02
                                    st.warning("📈 IA Calibrada: Ajustando peso de Tiros al Arco.")
                                elif error_total < -0.8:
                                    st.session_state.peso_xg += 0.02
                                    st.warning("📉 IA Calibrada: Ajustando peso de xG.")
                                else:
                                    st.success("🎯 Pronóstico preciso. IA mantenida.")
                                st.rerun() 
                            except Exception as e:
                                st.error(f"❌ Error al calibrar: {e}")
                            
    except Exception as e:
        st.error(f"⚠️ Error cargando la base de datos de calibración: {e}")
