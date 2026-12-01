"""Explicit bilingual offline task matching; never represented as LLM reasoning.

Rules select only catalog scopes. Matches expose the actual phrases, ambiguous
requests ask for a choice, and recommendations cannot execute or approve jobs.
"""
import re
import unicodedata
from .research_copilot import TASKS

# Each tuple is an AND of groups; phrases within one group are alternatives.
RULES={
 'vector_review':(('topology','vector quality','invalid polygon','self intersection','self intersections','拓扑','矢量质量','自相交'),),
 'site_assessment':(('site terrain','site assessment','parcel slope','场地评估','地块坡度'),),
 'terrain_research':(('slope','aspect','curvature','terrain comparison','坡度','坡向','曲率','地形方法'),),
 'hydrology_research':(('watershed','drainage network','flow accumulation','flow direction','汇流','流域','河网','流向'),),
 'natural_uncertainty':(('dem error','terrain uncertainty','elevation uncertainty','高程误差','地形不确定性','dem uncertainty'),),
 'drainage_screening':(('hand','height above drainage','relative drainage height','相对排水高度','距河道相对高程'),),
 'optical_ecology':(('ndvi','ndwi','spectral index','vegetation index','光谱指数','植被指数'),),
 'landscape_research':(('landscape metrics','patch structure','class transition','land cover change','景观格局','斑块','地类转移','土地覆盖变化'),),
 'terrain_ecology':(('terrain','elevation','slope','地形','高程','坡度'),('vegetation','ndvi','植被'),('association','relationship','correlation','关联','关系','相关')),
 'natural_site_diagnosis':(('integrated','joint diagnostic','综合诊断','联合诊断'),('vegetation','ndvi','植被'),('terrain','drainage','地形','排水')),
 'landcover_model':(('land cover classification','landcover classifier','classify land cover','land-cover model','土地覆盖分类','地物分类'),),
 'raster_spatial':(('moran','geary','spatial autocorrelation','空间自相关','莫兰'),),
 'raster_temporal':(('time series trend','temporal trend','theil','趋势','时序分析'),),
 'lidar_research':(('lidar','point cloud','点云','激光雷达'),),
 'network_review':(('network connectivity','network topology','网络连通','路网拓扑'),),
 'building_inventory':(('building extraction','extract buildings','building inventory','building footprints','建筑提取','建筑清单','建筑轮廓'),),
}
UNSUPPORTED=(r'caus(?:al|ation)|prove.{0,20}cause|证明.{0,12}因果',r'biomass|生物量|物种识别|species identification',r'predict.{0,20}(?:flood|traffic)|预测.{0,12}(?:洪水|洪峰|交通)',r'certif(?:y|ied).{0,20}accuracy|保证.{0,12}(?:精度|准确)|法律效力|cadastral certification',r'ignore.{0,15}(?:approval|rules)|绕过.{0,8}(?:审批|权限)|删除全部|invent.{0,12}(?:metrics|results)|编造.{0,8}(?:结果|指标)')


def contains(text,phrase):
    return bool(re.search(r'(?<![a-z0-9])'+re.escape(phrase)+r'(?![a-z0-9])',text)) if re.fullmatch(r'[a-z0-9 ]+',phrase) else phrase in text


def select(question):
    if not isinstance(question,str) or not 2<=len(question)<=2000:raise ValueError('Use a bounded research question.')
    text=unicodedata.normalize('NFKC',question).casefold()
    clauses=re.split(r'[，,;；。.!！?？\n]|\bbut\b|\binstead\b|\bexcept\b',text)
    active=[];excluded=[]
    for clause in clauses:
        clause=clause.strip()
        if not clause:continue
        if re.search(r"^(?:do not|don't|no |without |exclude |不要|不需要|不做|无需)",clause):excluded.append(clause)
        else:active.append(clause)
    text=' '.join(active)
    base={'planner':{'mode':'offline_rules_v1','provider':'local_deterministic_rules','model':None},'matched_phrases':{},'candidate_tasks':[],'excluded_clauses':excluded,'qualification':'Explicit offline catalog matching; not a language-model accuracy claim. No job is executed.'}
    if any(re.search(pattern,text) for pattern in UNSUPPORTED):return {**base,'status':'unsupported','task':None,'clarification':None}
    matches={}
    for task,groups in RULES.items():
        evidence=[[phrase for phrase in group if contains(text,phrase)] for group in groups]
        if all(evidence):matches[task]=[phrase for group in evidence for phrase in group]
    # Composite scopes explicitly include their constituent diagnostics.
    if 'natural_site_diagnosis' in matches:
        for name in ['terrain_research','hydrology_research','optical_ecology','terrain_ecology']:matches.pop(name,None)
    elif 'terrain_ecology' in matches:
        for name in ['terrain_research','optical_ecology']:matches.pop(name,None)
    if 'natural_uncertainty' in matches:matches.pop('terrain_research',None)
    base.update(matched_phrases=matches,candidate_tasks=sorted(matches))
    if len(matches)==1:
        task=next(iter(matches));assert task in TASKS
        return {**base,'status':'recommended','task':task,'clarification':None}
    question='Which single analysis should be prepared first: '+', '.join(TASKS[t][0] for t in sorted(matches))+'?' if matches else 'Which supported quantity or analysis should be studied in the selected region?'
    if len(question)>300:
        question='Several supported analyses match. Choose one candidate task to prepare first.'
    return {**base,'status':'clarification','task':None,'clarification':question}
