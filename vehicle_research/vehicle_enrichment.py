import csv
import io
import re
import zipfile
from pathlib import Path
import pandas as pd

KG_TO_LB = 1 / 0.45359237
DIMENSIONS = {'OL':'overall_length_mm','OW':'overall_width_mm','OH':'overall_height_mm',
              'WB':'wheelbase_mm','TWF':'front_track_width_mm','TWR':'rear_track_width_mm',
              'F':'front_overhang_mm','G':'rear_overhang_mm'}
SPEC_COLUMNS = ['cvs_curb_weight_lbs', *DIMENSIONS.values(), 'front_weight_distribution_pct',
                'rear_weight_distribution_pct', 'track_height_ratio']
RECALL_COMPONENTS = {'brake_recalls':r'BRAKE','steering_recalls':r'STEERING',
                     'airbag_recalls':r'AIR\s*BAG','seatbelt_recalls':r'SEAT\s*BELT',
                     'tire_recalls':r'TIRE','suspension_recalls':r'SUSPENSION',
                     'electrical_recalls':r'ELECTRICAL'}
RECALL_COLUMNS = ['total_recalls', *RECALL_COMPONENTS, 'safety_critical_recalls',
                  'has_safety_critical_recall', 'recalls_before_study_period']


def canonical_model(make, model, body, base):
    k = base.model_key(make, model, 'iihs', body)
    aliases = {('volkswagen','newbeetle'):'beetle', ('chevrolet','aveo5'):'aveo',
               ('ford','fusionhybrid'):'fusionhybrid', ('mitsubishi','rvr'):'outlandersport',
               ('toyota','prius'):'priushybrid'}
    k = aliases.get((make,k),k)
    return re.sub(r'(?<=\d)hd$', '', k)


def parse_cvs_model(make, model, base):
    s = base.norm(model)
    if s.startswith(make+' '): s=s[len(make)+1:]
    s=re.sub(r'\b(sh awd|quattro|xdrive|4matic)\b',' awd ',s)
    s=re.sub(r'\b(crewcab|crewmax)\b','crew cab',s)
    s=re.sub(r'\b(reg cab)\b','regular cab',s)
    s=re.sub(r'\b(2x4)\b','2wd',s)
    s=re.sub(r'\b(4x4)\b','4wd',s)
    if re.search(r'\b(suv|sport utility)\b',s): body='SUV'
    elif re.search(r'\b(minivan|van)\b',s): body='van'
    elif base.cab(s): body=base.cab(s)
    elif re.search(r'\b(pickup|p u)\b',s): body='pickup'
    elif re.search(r'\b(convertible|cabriolet|conv|roadster|spider)\b',s): body='convertible'
    elif re.search(r'\b(hatchback|hatch)\b',s): body='hatchback'
    elif re.search(r'\b(wagon)\b',s): body='wagon'
    elif re.search(r'\b(coupe)\b',s): body='coupe'
    elif re.search(r'\b(sedan)\b',s): body='sedan'
    else: body=None
    drives=set(re.findall(r'\b(fwd|rwd|awd|4wd|2wd)\b',s))
    drivetrain=next(iter(drives)).upper() if len(drives)==1 else None
    first=re.split(r'\b(?:[2345]\s*dr|[2345]\s*door|sedan|coupe|hatchback|hatch|wagon|suv|minivan|van|convertible|cabriolet|conv|roadster|spider|crew cab|double cab|extended cab|ext cab|regular cab|supercab|supercrew|king cab|access cab|pickup|p u|fwd|rwd|awd|4wd|2wd)\b',s,maxsplit=1)[0].strip()
    first=re.sub(r'\b\d\s+\d\s*l\b|\b\d\s*l\b|\b(v6|v8|i4|i 4)\b',' ',first).strip()
    first=re.sub(r'\s+hd\b','',first)
    hybrid=bool(re.search(r'\b(hybrid|fhev|hev|phev)\b',s))
    if hybrid and not re.search(r'\b(hybrid|fhev|hev|phev)\b',first): first+=' hybrid'
    first=re.sub(r'\b(fhev|hev)\b','hybrid',first)
    first=re.sub(r'\bphev\b','plugin hybrid',first)
    k=canonical_model(make,first,body,base)
    if make=='jeep' and 'wrangler' in k:
        if 'unlimited' in s or re.search(r'\b4\s*dr\b',s): k='wrangler4door'
        elif re.search(r'\b2\s*dr\b',s): k='wrangler2door'
    return k,body,drivetrain


def read_cvs(folder, base):
    frames=[]
    for path in sorted(folder.glob('*_en.csv')):
        year=int(path.name[:4]); raw=pd.read_csv(path,encoding='latin1'); raw.columns=raw.columns.str.strip()
        f=pd.DataFrame({'make':raw.MAKE.map(base.make_key), 'cvs_model':raw.MODEL,
                        'model_year':year,'measurement_year':pd.to_numeric(raw.MYR,errors='coerce').map(lambda x: 2000+x if pd.notna(x) and x<50 else 1900+x if pd.notna(x) and x<100 else x),
                        'cvs_source_file':path.name})
        f[['_key','body_style','drivetrain']]=pd.DataFrame([parse_cvs_model(m,s,base) for m,s in zip(f.make,f.cvs_model)],index=f.index)
        for col,target in DIMENSIONS.items():
            f[target]=pd.to_numeric(raw[col],errors='coerce').where(lambda x:x>0)*10
        f['cvs_curb_weight_lbs']=pd.to_numeric(raw.CW,errors='coerce').where(lambda x:x.between(300,6500))*KG_TO_LB
        wd=raw.WDIST.astype(str).str.extract(r'^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$').astype(float)
        wd=wd.where(wd.sum(axis=1).between(99,101))
        f['front_weight_distribution_pct']=wd[0]; f['rear_weight_distribution_pct']=wd[1]
        f['track_height_ratio']=f[['front_track_width_mm','rear_track_width_mm']].mean(axis=1,skipna=False)/f.overall_height_mm
        frames.append(f)
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=['make','_key','model_year','body_style','drivetrain','cvs_model','measurement_year','cvs_source_file',*SPEC_COLUMNS])


def drive_compatible(a,b,base):
    if pd.isna(a) or not a: return True
    if pd.isna(b) or not b: return False
    return bool(base.drive_set(b) and base.drive_set(b)<=base.drive_set(a))


def enrich_specs(frame, cvs, base):
    groups=base.groups(cvs)
    out=[]
    for r in frame.itertuples(index=False):
        k=canonical_model(r.make,r.model,r.body_style,base)
        g=groups.get((r.make,k,r.model_year))
        if g is not None:
            g=g[g.drivetrain.map(lambda x:drive_compatible(r.drivetrain,x,base))]
            if pd.notna(r.body_style):
                if r.body_style=='pickup': g=g[g.body_style.isin(['pickup','crew cab','extended cab','regular cab'])]
                else: g=g[g.body_style.eq(r.body_style)]
            elif g.body_style.nunique()>1: g=g.iloc[:0]
        if g is None: g=cvs.iloc[:0]
        if re.search(r'\bshort bed\b',base.norm(r.model)):
            g=g[g.cvs_model.str.contains(r'\bS/BOX\b|\bSHORT (?:BED|BOX)\b',case=False,regex=True,na=False)]
        elif re.search(r'\blong bed\b',base.norm(r.model)):
            g=g[g.cvs_model.str.contains(r'\bL/BOX\b|\bLONG (?:BED|BOX)\b',case=False,regex=True,na=False)]
        vals={c:g[c].median() for c in SPEC_COLUMNS}
        if not g.empty and g.cvs_curb_weight_lbs.notna().any():
            w=g.cvs_curb_weight_lbs.dropna()
            if w.max()/w.min()>1.20: vals['cvs_curb_weight_lbs']=float('nan')
        vals.update({'cvs_candidates':len(g),'cvs_models':' | '.join(sorted(g.cvs_model.unique())),
                     'cvs_measurement_years':' | '.join(str(int(y)) for y in sorted(g.measurement_year.dropna().unique())),
                     'cvs_source_files':' | '.join(sorted(g.cvs_source_file.unique())),
                     'cvs_weight_min_lbs':g.cvs_curb_weight_lbs.min(), 'cvs_weight_max_lbs':g.cvs_curb_weight_lbs.max()})
        out.append(vals)
    a=pd.DataFrame(out,index=frame.index)
    result=pd.concat([frame,a[SPEC_COLUMNS]],axis=1)
    result['curb_weight_source']='missing'
    result.loc[result.curb_weight_lbs.notna(),'curb_weight_source']='NHTSA'
    fill=result.curb_weight_lbs.isna() & result.cvs_curb_weight_lbs.notna()
    result.loc[fill,'curb_weight_source']='Transport Canada CVS'
    result.loc[fill,'curb_weight_lbs']=result.loc[fill,'cvs_curb_weight_lbs']
    a['curb_weight_source']=result.curb_weight_source
    return result,a


def read_recalls(folder, base):
    rows=[]
    for path in sorted(folder.glob('FLAT_RCL*.zip')):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.lower().endswith(('.txt','.lst')): continue
                with z.open(name) as raw:
                    for line in io.TextIOWrapper(raw,encoding='latin1',errors='replace'):
                        a=line.rstrip('\r\n').split('\t')
                        if len(a)<16 or a[10].strip()!='V' or not a[4].strip().isdigit(): continue
                        year=int(a[4]); date=a[15].strip()
                        if not 1980<=year<=2030 or len(date)!=8 or not date.isdigit(): continue
                        make=base.make_key(a[2]); model=base.txt(a[3]); campaign=a[1].strip()
                        if not campaign or not make or not model: continue
                        body=base.cab(model)
                        k=canonical_model(make,model,body,base)
                        rows.append((make,k,year,model,campaign,date,a[6],len(a)>27 and a[27].strip().upper() in {'Y','YES'}))
    d=pd.DataFrame(rows,columns=['make','_key','model_year','recall_model','campaign','recall_date','component','do_not_drive'])
    if d.empty: return d
    d['recall_date']=pd.to_datetime(d.recall_date,format='%Y%m%d',errors='coerce')
    return d.dropna(subset=['recall_date']).drop_duplicates()


def attach_recalls(master,audit,recalls,base):
    groups=base.groups(recalls)
    rows=[]
    for r,a in zip(master.itertuples(index=False),audit.itertuples(index=False)):
        k=canonical_model(r.make,r.model,r.body_style,base)
        g=groups.get((r.make,k,r.model_year),recalls.iloc[:0])
        years=re.findall(r'\d+',str(a.study_period)); start=int(years[0]); end=int(years[-1]); end=end if end>=100 else (start//100)*100+end
        before=g[g.recall_date<pd.Timestamp(start,1,1)] if not g.empty else g
        eligible=g[g.recall_date<=pd.Timestamp(end,12,31)] if not g.empty else g
        row={'recall_match_key':k,'recall_cutoff_year':end,'recall_model_key_found':bool(len(g)),
             'recall_models':' | '.join(sorted(g.recall_model.unique())), 'total_recalls':eligible.campaign.nunique(),
             'recalls_before_study_period':before.campaign.nunique()}
        for col,pattern in RECALL_COMPONENTS.items(): row[col]=eligible.loc[eligible.component.str.contains(pattern,case=False,regex=True,na=False),'campaign'].nunique()
        critical=eligible[eligible.component.str.contains(r'BRAKE|STEERING|AIR\s*BAG|SEAT\s*BELT|TIRE|SUSPENSION',case=False,regex=True,na=False) | eligible.do_not_drive.astype(bool)]
        row['safety_critical_recalls']=critical.campaign.nunique(); row['has_safety_critical_recall']=int(bool(len(critical)))
        if not len(g):
            for col in RECALL_COLUMNS: row[col]=float('nan')
        rows.append(row)
    return pd.DataFrame(rows,index=master.index)


def enrich_outputs(input_dir,output_dir,base):
    master=pd.read_csv(output_dir/'vehicles_master.csv'); audit=pd.read_csv(output_dir/'vehicles_match_audit.csv'); ratings=pd.read_csv(output_dir/'vehicles_nhtsa_ratings.csv')
    cvs=read_cvs(input_dir/'cvs_canada',base)
    master2,sa=enrich_specs(master,cvs,base); ratings2,ra=enrich_specs(ratings,cvs,base)
    cvs.drop(columns=['_key']).to_csv(output_dir/'vehicles_specifications.csv',index=False)
    recall=read_recalls(input_dir/'recalls',base)
    defects=attach_recalls(master,audit,recall,base)
    identity=['make','model','model_year','vehicle_class','vehicle_size','body_style','drivetrain']
    pd.concat([master[identity],defects],axis=1).to_csv(output_dir/'vehicles_defects.csv',index=False)
    master2=pd.concat([master2,defects[RECALL_COLUMNS]],axis=1)
    master2.to_csv(output_dir/'vehicles_master.csv',index=False); ratings2.to_csv(output_dir/'vehicles_nhtsa_ratings.csv',index=False)
    pd.concat([audit,sa,defects],axis=1).to_csv(output_dir/'vehicles_match_audit.csv',index=False)
    pd.concat([ratings[identity],ra],axis=1).to_csv(output_dir/'vehicles_ratings_spec_audit.csv',index=False)
    assert len(master2)==len(master)
    for col in base.COLUMNS:
        if col!='curb_weight_lbs': pd.testing.assert_series_equal(master2[col],master[col])
    assert master2.loc[master.curb_weight_lbs.notna(),'curb_weight_lbs'].equals(master.loc[master.curb_weight_lbs.notna(),'curb_weight_lbs'])
    print('CVS raw rows:',len(cvs),'recall campaign/component rows:',len(recall))
    print('Master CVS matches:',int(sa.cvs_candidates.gt(0).sum()),'new weights:',int((master2.curb_weight_source=='Transport Canada CVS').sum()))
    print('Ratings CVS matches:',int(ra.cvs_candidates.gt(0).sum()),'new weights:',int((ratings2.curb_weight_source=='Transport Canada CVS').sum()))
    print('Recall matched rows:',int(defects.recall_model_key_found.sum()))
    for name,cols in {'Q1':['curb_weight_lbs','registered_vehicle_years','multi_vehicle_death_rate','single_vehicle_death_rate'], 'Q2':['static_stability_factor','registered_vehicle_years','rollover_death_rate'], 'Q4':['combined_mpg','overall_death_rate'], 'Q5':['curb_weight_lbs','overall_stars','overall_death_rate']}.items():
        print('Enriched',name,len(master2.dropna(subset=cols)))
