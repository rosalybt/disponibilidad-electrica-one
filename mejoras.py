import io
import numpy as np
import pandas as pd
from markov_one import datos, markov, variables, simulacion, diagnosticos
from markov_one.analisis import analizar

def cargar_archivo(contenido, nombre):
    b=io.BytesIO(contenido)
    if nombre.lower().endswith('.csv'):
        d=pd.read_csv(b, sep=None, engine='python')
    else:
        libro=pd.ExcelFile(b)
        if any(str(s).isdigit() for s in libro.sheet_names):
            d=datos.extraer(b, [int(s) for s in libro.sheet_names if str(s).isdigit()])
        else:
            d=pd.read_excel(libro)
    d.columns=[str(c).strip().upper() for c in d.columns]
    d=d.rename(columns={'FECHA':'fecha'})
    if not {'fecha','ASAI','SAIFI'} <= set(d): raise ValueError('Se requieren fecha, ASAI y SAIFI.')
    d=d[['fecha','ASAI','SAIFI']].copy()
    d['fecha']=pd.to_datetime(d.fecha,errors='raise').dt.to_period('M').dt.to_timestamp()
    for c in ['ASAI','SAIFI']: d[c]=pd.to_numeric(d[c],errors='raise')
    d=d.sort_values('fecha').reset_index(drop=True)
    if d.isna().any().any() or not np.isfinite(d[['ASAI','SAIFI']]).all().all(): raise ValueError('Hay datos faltantes o no finitos.')
    if not d.ASAI.between(0,1,inclusive='neither').all() or (d.SAIFI<0).any(): raise ValueError('ASAI debe estar entre 0 y 1 (sin extremos para Beta); SAIFI no negativo.')
    if len(d)<12 or d.fecha.duplicated().any() or not (d.fecha.dt.to_period('M').astype('int64').diff().dropna()==1).all(): raise ValueError('Se requieren al menos 12 meses consecutivos, sin duplicados.')
    return d

def preparar(d):
    if len(d)<12 or not d.ASAI.between(0,1,inclusive='neither').all(): raise ValueError('Seleccione al menos 12 meses y ASAI estrictamente entre 0 y 1.')
    if d.ASAI.nunique()<3: raise ValueError('Se requieren tres niveles distintos de ASAI.')
    r=analizar(d)
    if not r['regular']: raise ValueError('La matriz estimada no es regular; seleccione otra ventana. El laboratorio permite explorar matrices no regulares.')
    return r

def resultados(d,r,ini,meses,reps,semilla,premio,perdida,umbral,lab,labini,labmeses,diag,fuente):
    n=markov.NOMBRES_ESTADOS; x=r['x']; a,b=variables.ajustar_beta(x)
    tr=markov.trayectoria_distribuciones(np.eye(3)[ini],r['P'],meses)
    mc,k=simulacion.simular_cadena(r['P'],ini,meses,reps,semilla)
    g,v=variables.juego(r['p_estados'][2],premio,perdida)
    def frame(m): return pd.DataFrame(m,index=n,columns=n)
    return {'Parametros':pd.DataFrame({'Valor':[fuente,str(d.fecha.min().date()),str(d.fecha.max().date()),n[ini],meses,reps,semilla,premio,perdida,umbral]},index=['Fuente','Inicio','Fin','Estado inicial','Meses','Replicas','Semilla','Premio','Perdida','Umbral ASAI']), 'Datos':d.assign(Estado=np.array(n)[r['estados']]).set_index('fecha'), 'Resumen':pd.DataFrame({'Valor':[r['media'],r['varianza'],r['desviacion'],*r['limites'],g,v,a,b,variables.fda_empirica(x,umbral),float(variables.fda_beta(umbral,a,b)),variables.estadistico_ks(x,a,b),markov.esperanza_visitas(r['P'],ini,meses),k.mean()]},index=['Media','Varianza','Desviacion','Tercil 1','Tercil 2','Esperanza juego','Varianza juego','Beta a','Beta b','FDA empirica','FDA Beta','KS','E meses baja exacta','E meses baja simulada']), 'PMF':pd.DataFrame({'Probabilidad':r['p_estados']},index=n),'Conjunta':pd.DataFrame(r['conjunta'],index=n,columns=['F=0','F=1']),'Marginales':pd.DataFrame(r['producto_marginales'],index=n,columns=['F=0','F=1']),'N':frame(r['N']),'P':frame(r['P']),'Estacionaria':pd.DataFrame({'Probabilidad':r['pi']},index=n),'Evolucion':pd.DataFrame(tr,columns=n),'Convergencia':pd.DataFrame(diagnosticos.curva_convergencia(r['P']),columns=n),'Monte Carlo':pd.DataFrame({'Exacta':tr[-1],'Simulada':mc},index=n),'Meses en baja':pd.DataFrame({'Probabilidad':np.bincount(k,minlength=meses+1)/reps}),'LGN':pd.DataFrame({'Promedio':simulacion.promedio_acumulado(x,reps,semilla)[::max(1,reps//500)]}), 'TLC':pd.DataFrame({'Frecuencia':np.histogram(simulacion.medias_muestrales(x,30,5000,semilla),bins=25)[0]},index=np.histogram(simulacion.medias_muestrales(x,30,5000,semilla),bins=25)[1][:-1]), 'Diagnostico':pd.DataFrame({'Valor':diag}),'Laboratorio parametros':pd.DataFrame({'Valor':[n[labini],labmeses,markov.es_regular(lab)]},index=['Estado inicial','Meses','Regular']), 'Laboratorio P':frame(lab),'Laboratorio evolucion':pd.DataFrame(markov.trayectoria_distribuciones(np.eye(3)[labini],lab,labmeses),columns=n)}

def excel(tablas):
    b=io.BytesIO()
    with pd.ExcelWriter(b,engine='openpyxl') as w:
        for nombre,t in tablas.items():
            t.to_excel(w,sheet_name=nombre)
            s=w.sheets[nombre]; s.freeze_panes='B2'
            for col in s.columns:
                s.column_dimensions[col[0].column_letter].width=min(65,max(14,max(len(str(c.value or '')) for c in col)+2))
    return b.getvalue()

def pdf(tablas):
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, Image, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    b=io.BytesIO(); styles=getSampleStyleSheet(); story=[Paragraph('Disponibilidad del servicio eléctrico | Resultados',styles['Title'])]
    for nombre,t in tablas.items():
        story.extend([Paragraph(nombre,styles['Heading2'])]); rows=[[str(t.index.name or 'Índice')]+list(map(str,t.columns))]
        for i,row in t.iterrows(): rows.append([str(i)]+[f'{v:.6g}' if isinstance(v,(float,np.floating)) else str(v) for v in row])
        tb=Table(rows,repeatRows=1); tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#087E86')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTSIZE',(0,0),(-1,-1),8),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#EDF2F5')])]))
        story.extend([tb,Spacer(1,10)])
        if nombre in ['Datos','Evolucion','Convergencia','Monte Carlo','Meses en baja','Laboratorio evolucion','LGN','TLC']:
            fig,ax=plt.subplots(figsize=(7,2.6)); q=t[['ASAI']] if nombre=='Datos' else t; q.plot(ax=ax,kind='bar' if nombre in ['Monte Carlo','Meses en baja','TLC'] else 'line'); ax.set_title(nombre); fig.tight_layout(); im=io.BytesIO(); fig.savefig(im,format='png',dpi=120); plt.close(fig); im.seek(0); story.append(Image(im,width=470,height=175))
    SimpleDocTemplate(b,pagesize=landscape(A4),title='Resultados ONE').build(story); return b.getvalue()
