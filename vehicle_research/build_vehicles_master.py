import argparse
import re
from pathlib import Path
import pandas as pd

COLUMNS = '''make model model_year vehicle_class vehicle_size body_style drivetrain
curb_weight_lbs static_stability_factor overall_stars frontal_stars side_stars
rollover_stars blind_spot_detection adaptive_cruise_control forward_collision_warning
lane_departure_warning crash_imminent_braking electronic_stability_control
overall_death_rate multi_vehicle_death_rate single_vehicle_death_rate
rollover_death_rate registered_vehicle_years city_mpg highway_mpg combined_mpg fuel_type'''.split()
NMAP = dict(zip(COLUMNS[7:19], '''CURB_WEIGHT STATIC_STABI_FACTOR OVERALL_STARS
OVERALL_FRNT_STARS OVERALL_SIDE_STARS ROLLOVER_STARS BLIND_SPOT_DETECTION
ADAPTIVE_CRUISE_CONTROL FRNT_COLLISION_WARNING LANE_DEPARTURE_WARNING
CRASH_IMMINENT_BRAKE NHTSA_ESC'''.split()))
IMAP = dict(zip(COLUMNS[19:24], ['overall_death_rate','multi_vehicle_rate','single_vehicle_rate','sv_rollover_rate','exposure_vehicle_years']))
EMAP = dict(zip(COLUMNS[24:], ['city08','highway08','comb08','fuelType']))
STARS = COLUMNS[9:13]
FEATURES = COLUMNS[13:19]

def txt(x):
    return '' if pd.isna(x) else str(x).strip().lower()

def norm(x):
    return re.sub(r'[^a-z0-9]+', ' ', txt(x)).strip()

def key(x):
    return norm(x).replace(' ', '')

def make_key(x):
    return {'vw':'volkswagen','chevy':'chevrolet','mercedes':'mercedesbenz'}.get(key(x),key(x))

def drive(x):
    s=norm(x)
    mapping={'front wheel drive':'FWD','rear wheel drive':'RWD','all wheel drive':'AWD',
             '4 wheel drive':'4WD','part time 4 wheel drive':'4WD','4 wheel or all wheel drive':'4WD/AWD',
             '2 wheel drive':'2WD','4x2':'2WD','4x4':'4WD','adw':'AWD'}
    if s in mapping: return mapping[s]
    tokens=s.upper().split()
    return '/'.join(sorted(set(tokens))) if tokens and set(tokens)<= {'FWD','RWD','AWD','4WD','2WD'} else None

def drive_set(x):
    if pd.isna(x) or not isinstance(x, str) or not x.strip(): return set()
    result=set()
    for t in x.split('/'):
        result.update({'2WD':{'FWD','RWD'},'4WD':{'4WD','AWD'},'AWD':{'4WD','AWD'}}.get(t,{t}))
    return result

def compatible_drive(wanted, candidate):

    if pd.isna(wanted) or not wanted: return True
    a,b=drive_set(wanted),drive_set(candidate)
    return bool(a and b and b<=a)

def cab(s):
    s=norm(s)

    if 'tacoma' in s and re.search(r'\bdouble(?: cab)?\b',s): return 'crew cab'
    if re.search(r'\b(crew max|crewmax|super crew|supercrew|crew cab|crew|mega cab)\b',s): return 'crew cab'
    if re.search(r'\b(double cab|double|quad cab|quad|access cab|king cab|supercab|super cab|super|extended cab|extended|ext cab|ext|xtra)\b',s): return 'extended cab'
    if re.search(r'\b(regular cab|regular|standard cab)\b',s): return 'regular cab'
    return None

def named_body(s):
    s=norm(s)
    if re.search(r'\b(hatchback|hatch|5dr|5 dr|3dr|3 dr)\b',s): return 'hatchback'
    if re.search(r'\b(sedan|4dr|4 dr|4 door)\b',s): return 'sedan'
    if re.search(r'\b(coupe|2dr|2 dr|2 door)\b',s): return 'coupe'
    if re.search(r'\b(convertible|cabriolet|roadster)\b',s): return 'convertible'
    if re.search(r'\b(wagon|sportwagen)\b',s): return 'wagon'
    return None

def nbody(style,model,vehicle_type):
    s=norm(style); t=norm(vehicle_type)
    if re.search(r'\bpu cc\b',s): return 'crew cab'
    if re.search(r'\bpu ec\b',s): return 'extended cab'
    if re.search(r'\bpu rc\b',s): return 'regular cab'
    if 'truck' in t or 'pickup' in t or 'cab' in s:
        return cab(s) or cab(model) or ('pickup' if t in {'truck','pickup'} else None)
    if 'suv' in s or 'sport utility' in t: return 'SUV'
    if re.search(r'\b(hb|hatchback)\b',s): return 'hatchback'
    if s=='c' or 'convertible' in s: return 'convertible'
    if 'wagon' in s or s=='sw': return 'wagon'
    if 'van' in s or s in {'mv','pv','cv'}: return 'van'
    return named_body(s) or None

def ibody(category,model):
    if category in {'SUV','luxury SUV'}: return 'SUV'
    if category=='pickup': return cab(model) or 'pickup'
    if category in {'minivan','large van'}: return 'van'
    return named_body(model) or {'4-door car':'sedan','2-door car':'coupe','station wagon':'wagon'}.get(category)


ALIASES={('mazda','mazda2'):'2',('mazda','mazda3'):'3',('mazda','mazda6'):'6',
         ('ford','fusionhev'):'fusionhybrid',('ford','fusionenergi'):'fusionpluginhybrid',
         ('ford','cmaxhev'):'cmaxhybrid',('ford','cmaxenergi'):'cmaxpluginhybrid',
         ('jeep','wranglerunlimited'):'wrangler4door',('jeep','wrangler'):'wrangler2door'}

def model_key(make,model,source,body=None):
    s=norm(model)
    s=re.sub(r'\b(fwd|rwd|awd|4wd|2wd|4x4|4x2)\b',' ',s)
    if make=='jeep' and key(s) in {'wrangler2door','wrangler4door','wranglerunlimited','wrangler'}:
        if source=='iihs' and key(s)=='wrangler': return 'wranglerunspecified'


        return ALIASES.get((make,key(s)),key(s))
    if body in {'crew cab','extended cab','regular cab','pickup'}:
        s=re.sub(r'\b(short bed|long bed|crew max|crewmax|super crew|supercrew|crew cab|crew|mega cab|double cab|double|quad cab|quad|access cab|king cab|supercab|super cab|super|extended cab|extended|ext cab|ext|xtra|regular cab|regular|standard cab)\b',' ',s)
    s=re.sub(r'\b(sedan|coupe|hatchback|hatch|2dr|4dr|5dr|3dr|2 dr|4 dr|5 dr|3 dr|2 door|4 door|convertible|cabriolet)\b',' ',s)
    k=key(s)
    return ALIASES.get((make,k),k)

def feature(x):
    s=txt(x)
    if not s or s in {'-','tbd','n/a','unknown'}: return None
    if s in {'no','none','not equipped','not available','unavailable'}: return 'unavailable'
    if s=='yes': return 'available_unspecified'
    std=bool(re.search(r'standard|stanard',s))
    opt=bool(re.search(r'optional|option|\bavail\b',s))
    absent=bool(re.search(r'\bnone\b|not equipped|not available',s))
    if s=='both' or (std and opt) or (absent and (std or opt)): return 'mixed'
    if std: return 'standard'
    if opt: return 'optional'
    return None

def numeric(x,lo=None,hi=None):
    v=pd.to_numeric(x,errors='coerce')
    if pd.isna(v) or (lo is not None and v<lo) or (hi is not None and v>hi): return None
    return v

def consensus(series):
    values=series.dropna().unique()
    return values[0] if len(values)==1 else None

def nclass(row):
    s=norm(row.VEHICLE_CLASS); t=norm(row.VEHICLE_TYPE); b=row.body_style
    if s=='suv' or b=='SUV' or 'sport utility' in t: return 'SUV'
    if s=='truck' or b in {'crew cab','extended cab','regular cab','pickup'} or t in {'truck','pickup'}: return 'pickup'
    if s=='van' or b=='van' or t=='van': return 'van'
    if s=='passenger car' or t=='pc' or 'passenger car' in t: return 'passenger car'
    return s or t or None

def nsize(t):

    s=norm(t)
    return s.replace(' passenger car','') if s.endswith(' passenger car') else None

def prepare_nhtsa(path):
    raw=pd.read_csv(path,low_memory=False)
    n=pd.DataFrame({'make':raw.MAKE.map(make_key),'model':raw.MODEL.map(txt),
                    'model_year':pd.to_numeric(raw.MODEL_YR,errors='coerce'),
                    'drivetrain':raw.DRIVE_TRAIN.map(drive)})
    n['body_style']=[nbody(a,b,c) for a,b,c in zip(raw.BODY_STYLE,raw.MODEL,raw.VEHICLE_TYPE)]
    n['vehicle_class']=pd.concat([raw[['VEHICLE_CLASS','VEHICLE_TYPE']],n[['body_style']]],axis=1).apply(nclass,axis=1)
    n['vehicle_size']=raw.VEHICLE_TYPE.map(nsize)
    n['_key']=[model_key(a,b,'nhtsa',c) for a,b,c in zip(n.make,n.model,n.body_style)]
    for target,src in NMAP.items():
        if target in FEATURES: n[target]=raw[src].map(feature)
        elif target in STARS: n[target]=raw[src].map(lambda x:numeric(x,1,5))
        elif target=='curb_weight_lbs': n[target]=raw[src].map(lambda x:numeric(x,1))
        else: n[target]=raw[src].map(lambda x:numeric(x,0.01))
    return n[n.make.ne('') & n._key.ne('') & n.model_year.notna()].drop_duplicates()

def prepare_epa(path):
    raw=pd.read_csv(path,low_memory=False)
    e=pd.DataFrame({'make':raw.make.map(make_key),'model':raw.model.map(txt),
                    'model_year':pd.to_numeric(raw.year,errors='coerce'),'drivetrain':raw.drive.map(drive)})
    def ebody(model,cls):
        if 'pickup' in txt(cls): return cab(model) or 'pickup'
        if 'sport utility' in txt(cls): return 'SUV'
        if 'van' in txt(cls): return 'van'
        return named_body(model) or ('wagon' if 'station wagon' in txt(cls) else None)
    e['body_style']=[ebody(a,b) for a,b in zip(raw.model,raw.VClass)]
    e['_key']=[model_key(a,b,'epa',c) for a,b,c in zip(e.make,e.model,e.body_style)]
    for target,src in EMAP.items():
        e[target]=raw[src].map(txt).replace('',None) if target=='fuel_type' else pd.to_numeric(raw[src],errors='coerce').where(lambda x:x>0)

    electric=raw.fuelType1.map(txt).isin(['electricity','hydrogen'])
    e.loc[electric,['city_mpg','highway_mpg','combined_mpg']]=float('nan')
    return e.drop_duplicates()

def groups(df):
    return {k:g for k,g in df.groupby(['make','_key','model_year'],sort=False)}

def aggregate_n(g):
    if g.empty: return {}
    out={c:g[c].median() if g[c].notna().any() else None for c in COLUMNS[7:9]}
    out.update({c:consensus(g[c]) for c in STARS})
    for c in FEATURES:
        vals=g[c].dropna().unique()
        out[c]=vals[0] if len(vals)==1 else ('mixed' if len(vals)>1 else None)
    return out

def aggregate_e(g):
    if g.empty: return {}
    out={c:g[c].median() if g[c].notna().any() else None for c in COLUMNS[24:27]}
    out['fuel_type']=' | '.join(sorted(g.fuel_type.dropna().unique())) or None
    return out

def select_n(g,wanted,body,category,explicit):
    if g is None: return pd.DataFrame()
    if wanted: g=g[g.drivetrain.map(lambda x:compatible_drive(wanted,x))]
    if body=='pickup': return g[g.body_style.isin(['pickup','crew cab','extended cab','regular cab'])]
    if body:
        exact=g[g.body_style.eq(body)]
        if not exact.empty: return exact


        if not explicit and body in {'sedan','wagon'} and set(g.body_style.dropna())=={'hatchback'}:
            return g[g.body_style.eq('hatchback')]
        return g.iloc[:0]
    allowed=['sedan','coupe','hatchback','wagon','convertible']
    if category=='wagon/minivan': allowed+=['van','SUV']
    g=g[g.body_style.isin(allowed)]
    return g if g.body_style.nunique()<=1 else g.iloc[:0]

def select_e(g,wanted,body,known_bodies):
    if g is None: return pd.DataFrame(), 'unmatched'
    if wanted: g=g[g.drivetrain.map(lambda x:compatible_drive(wanted,x))]
    if g.empty: return g,'unmatched'
    if body=='pickup': return g[g.body_style.isin(['pickup','crew cab','extended cab','regular cab'])],'model-level pickup'
    if body in {'crew cab','extended cab','regular cab'}:
        exact=g[g.body_style.eq(body)]
        if not exact.empty: return exact,'body-specific'

        return g[g.body_style.eq('pickup')],'pickup cab proxy'
    if body=='SUV':

        return g[g.body_style.isin(['SUV','wagon']) | g.body_style.isna()],'model/drive'
    if body=='van': return g[g.body_style.eq('van')],'body-specific'
    if not body:
        if len(known_bodies)>1: return g.iloc[:0],'ambiguous body'
        return g,'model/drive'
    exact=g[g.body_style.eq(body)]
    unknown=g[g.body_style.isna()]
    if len(known_bodies-{body})>0:
        return exact, 'body-specific; ambiguous unlabeled rows excluded'
    if body=='hatchback': exact=g[g.body_style.isin(['hatchback','wagon'])]
    return pd.concat([exact,unknown]).drop_duplicates(), 'body-compatible'

def iihs_class(category):
    value=norm(category)
    return {'4 door car':'car','2 door car':'car','cars':'car',
            'luxury cars':'luxury car','sports cars':'sports car',
            'suvs':'suv','luxury suvs':'luxury suv','pickups':'pickup',
            'station wagon':'wagon/minivan','minivan':'wagon/minivan',
            'station wagons minivans':'wagon/minivan','wagon minivan':'wagon/minivan','large vans':'large van'}.get(value,value)


def prepare_iihs(input_dir):
    old_path=input_dir/'iihs_driver_death_rates_2006-2018.csv'
    new_path=input_dir/'iihs_all_models_2020_2023.csv'
    old=pd.read_csv(old_path)
    new=pd.read_csv(new_path)
    old['iihs_input_file']=old_path.name
    old['driver_death_rate_ci_low']=old['ci_low']
    old['driver_death_rate_ci_high']=old['ci_high']
    recent=new.rename(columns={'model_year':'rated_model_year',
                               'model_and_variant':'model',
                               'vehicle_type':'vehicle_category',
                               'size':'size_class',
                               'driver_rate':'overall_death_rate',
                               'span_start':'model_year_start',
                               'span_end':'model_year_end',
                               'driver_ci_low':'driver_death_rate_ci_low',
                               'driver_ci_high':'driver_death_rate_ci_high',
                               'other_driver_rate':'other_driver_death_rate',
                               'other_ci_low':'other_driver_death_rate_ci_low',
                               'other_ci_high':'other_driver_death_rate_ci_high',
                               'class_driver_rate':'class_driver_death_rate',
                               'class_other_driver_rate':'class_other_driver_death_rate'}).copy()
    recent['vehicle_category']=recent.vehicle_category.map({
        'Cars':'car','SUVs':'SUV','Luxury SUVs':'luxury SUV','Pickups':'pickup',
        'Luxury cars':'luxury car','Sports cars':'sports car',
        'Station wagons/minivans':'wagon/minivan','Large vans':'large van'})
    if recent.vehicle_category.isna().any():
        raise ValueError('Unexpected vehicle_type in recent IIHS dataset')
    recent['study_period']=recent.rated_model_year.map({2020:'2018-21',2023:'2021-24'})
    recent['source_file']=new_path.name
    recent['iihs_input_file']=new_path.name
    recent['source_page']=None
    recent['iihs_original_category']=new.vehicle_type
    old['iihs_original_category']=old.vehicle_category
    for src in IMAP.values():
        if src not in recent: recent[src]=float('nan')
    return pd.concat([old,recent],ignore_index=True,sort=False)


def build(input_dir,output_dir):
    i=prepare_iihs(input_dir)
    n=prepare_nhtsa(input_dir/'Safercar_data.csv')
    e=prepare_epa(input_dir/'vehicles.csv.zip')
    ng,eg=groups(n),groups(e)
    rows=[]; audit=[]
    for r in i.itertuples(index=False):
        mk=make_key(r.make); body=ibody(r.vehicle_category,r.model); d=drive(r.drive)
        k=model_key(mk,r.model,'iihs',body); lookup=(mk,k,r.rated_model_year)
        nc=ng.get(lookup); ec=eg.get(lookup)
        nsel=select_n(nc,d,body,r.vehicle_category,bool(named_body(r.model)))
        resolved=consensus(nsel.body_style) if not nsel.empty else None
        final_body=resolved or body

        final_drive=d or (consensus(nsel.drivetrain) if not nsel.empty else None)
        kb=set(nc.body_style.dropna()) if nc is not None else set()
        esel,rule=select_e(ec,final_drive,final_body,kb)

        if not final_drive and not esel.empty: final_drive=consensus(esel.drivetrain)
        if not final_body and not esel.empty: final_body=consensus(esel.body_style)
        row={'make':mk,'model':txt(r.model),'model_year':r.rated_model_year,
             'vehicle_class':iihs_class(r.vehicle_category),'vehicle_size':r.size_class.lower(),
             'body_style':final_body,'drivetrain':final_drive}
        row.update({c:numeric(getattr(r,src),1 if c=='registered_vehicle_years' else 0) for c,src in IMAP.items()})
        row.update(aggregate_n(nsel)); row.update(aggregate_e(esel)); rows.append(row)
        audit.append({'output_row':len(rows),'study_period':r.study_period,'model_year_start':r.model_year_start,
                      'model_year_end':r.model_year_end,'iihs_vehicle':r.vehicle,'make':mk,'model':txt(r.model),
                      'model_year':r.rated_model_year,'vehicle_class':row['vehicle_class'],'iihs_drive':d,
                      'nhtsa_candidates':len(nsel),'nhtsa_models':' | '.join(sorted(nsel.model.unique())) if not nsel.empty else '',
                      'nhtsa_bodies':' | '.join(sorted(nsel.body_style.dropna().unique())) if not nsel.empty else '',
                      'epa_candidates':len(esel),'epa_models':' | '.join(sorted(esel.model.unique())) if not esel.empty else '',
                      'epa_match_rule':rule,'source_file':r.source_file,'source_page':r.source_page,
                      'iihs_input_file':r.iihs_input_file,'iihs_original_category':r.iihs_original_category,
                      'driver_death_rate_ci_low':r.driver_death_rate_ci_low,
                      'driver_death_rate_ci_high':r.driver_death_rate_ci_high,
                      'other_driver_death_rate':r.other_driver_death_rate,
                      'other_driver_death_rate_ci_low':r.other_driver_death_rate_ci_low,
                      'other_driver_death_rate_ci_high':r.other_driver_death_rate_ci_high,
                      'class_driver_death_rate':r.class_driver_death_rate,
                      'class_other_driver_death_rate':r.class_other_driver_death_rate})
    master=pd.DataFrame(rows).reindex(columns=COLUMNS)

    ratings=[]
    for ks,g in n.groupby(['make','model','model_year','body_style','drivetrain'],dropna=False,sort=True):
        row=dict(zip(['make','model','model_year','body_style','drivetrain'],ks))
        row.update({c:consensus(g[c]) for c in ['vehicle_class','vehicle_size']})
        row.update(aggregate_n(g)); ratings.append(row)
    ratings=pd.DataFrame(ratings).reindex(columns=COLUMNS)
    ratings=ratings[ratings.overall_stars.notna()].copy()

    assert len(master)==len(i)
    recent=i.iihs_input_file.eq('iihs_all_models_2020_2023.csv')
    assert master.loc[recent,COLUMNS[20:24]].isna().all().all()
    assert not master.duplicated(['make','model','model_year','vehicle_class','vehicle_size','body_style','drivetrain']).any()
    assert list(master.columns)==COLUMNS and list(ratings.columns)==COLUMNS
    for c,src in IMAP.items():
        pd.testing.assert_series_equal(master[c].astype(float),pd.to_numeric(i[src]).astype(float),check_names=False)
    for frame in [master,ratings]:
        for c in STARS: assert frame[c].dropna().isin(range(1,6)).all()
        for c in COLUMNS[7:9]: assert frame[c].dropna().gt(0).all()
        frame['model_year']=frame.model_year.astype('Int64')
    output_dir.mkdir(parents=True,exist_ok=True)
    master.to_csv(output_dir/'vehicles_master.csv',index=False)
    ratings.to_csv(output_dir/'vehicles_nhtsa_ratings.csv',index=False)
    pd.DataFrame(audit).to_csv(output_dir/'vehicles_match_audit.csv',index=False)
    print(f'Master: {len(master)} rows; NCAP rated configurations: {len(ratings)}')
    print('Master non-missing counts:\n',master.notna().sum().to_string())
    print('Complete cases (minimum variables):')
    for question,cols in {'Q1':['curb_weight_lbs','multi_vehicle_death_rate','single_vehicle_death_rate'],
                          'Q2':['static_stability_factor','rollover_death_rate'],
                          'Q4':['combined_mpg','overall_death_rate'],
                          'Q5':['curb_weight_lbs','overall_stars','overall_death_rate']}.items():
        print(question,len(master.dropna(subset=cols)))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Build vehicle safety and fuel economy datasets from IIHS, NHTSA and EPA.')
    parser.add_argument('--input-dir',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args(); build(args.input_dir,args.output_dir)
    import sys
    from vehicle_enrichment import enrich_outputs
    enrich_outputs(args.input_dir,args.output_dir,sys.modules[__name__])
