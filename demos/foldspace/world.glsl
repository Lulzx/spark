#version 300 es
precision highp float;
out vec4 frag;
uniform vec2 resolution;
uniform vec3 eye, target, key, glow;
uniform float zoom, scale, time, detail;
uniform int steps;
uniform bool tunnel;
uniform float travel;


// FOLD

float hash(vec2 p){
    vec3 q=fract(p.xyx*vec3(.1031,.1030,.0973));
    q+=dot(q,q.yzx+33.33);
    return fract((q.x+q.y)*q.z);
}
vec4 field(vec3 p){
    float bore=.0;
    if(tunnel){
        // Eight mirrored sectors surround a central flight path.
        float r=length(p.xy);
        bore=.38-r;
        float angle=atan(p.y,p.x)+.68*p.z+.09*sin(p.z*2.+time*.4);
        angle=abs(mod(angle+.3926991,.7853982)-.3926991);
        p.xy=r*vec2(cos(angle),sin(angle));
        p.z=mod(p.z+1.,2.)-1.;
        p.x-=1.31;
    }
    float inv=1., trap=10., ridge=10.;
    for(int i=0;i<16;i++){
        if(i>=steps || dot(p,p)>64.)break;
        p=foldPoint(p);
        inv/=scale;
        if(i<4)trap=min(trap,abs(p.z));
        ridge=min(ridge,length(p.xy));
    }
    vec3 q=abs(p)-.79;
    float box=length(max(q,0.))+min(max(q.x,max(q.y,q.z)),0.)-.16;
    float estimate=box*inv;
    if(tunnel)estimate=max(bore,estimate)*.61;
    return vec4(estimate,trap,ridge,inv);
}
float dist(vec3 p){return field(p).x;}
vec3 normalAt(vec3 p,float e){
    vec2 v=vec2(1.,-1.);
    return normalize(v.xyy*dist(p+v.xyy*e)+v.yyx*dist(p+v.yyx*e)
                    +v.yxy*dist(p+v.yxy*e)+v.xxx*dist(p+v.xxx*e));
}
vec3 sky(vec3 d){
    float sun=max(0.,dot(d,normalize(vec3(.65,.32,-1.))));
    float star=hash(floor(d.xy/(abs(d.z)+.4)*650.));
    return vec3(.002,.004,.009)+key*(.016+.04*max(0.,d.y)+.24*pow(sun,9.))
          +glow*(.035*pow(sun,3.)+.22*pow(sun,42.))+vec3(1.)*pow(star,950.)*.33;
}
void main(){
    vec2 uv=(2.*gl_FragCoord.xy-resolution.xy)/resolution.y;
    vec3 ro=eye;
    if(tunnel)ro=vec3(.032*sin(time*.4),.046*cos(time*.32),travel);
    vec3 front=tunnel?normalize(vec3(target.xy,-1.)):normalize(target-eye),right=normalize(cross(front,vec3(0,1,0))),up=cross(right,front);
    vec3 d=normalize(front*zoom+right*uv.x+up*uv.y);
    float t=0., mist=0., light=0., e=.0001;
    vec4 hit;
    bool surface=false;
    float noise=hash(gl_FragCoord.xy);
    for(int i=0;i<122;i++){
        vec3 p=ro+t*d;
        hit=field(p);
        e=max(.000002,detail*t/(zoom*resolution.y));
        if(hit.x<e){surface=true;break;}
        light+=.011*exp(-hit.x*32.)*exp(-hit.y*65.);
        mist+=.008*exp(-hit.x*10.);
        t+=hit.x*.84;
        if(t>12.)break;
    }
    vec3 col=sky(d);
    if(surface){
        vec3 p=ro+d*t;
        vec3 n=normalAt(p,e*.64);
        vec3 l=normalize(vec3(-.55,.85,.32)+.35*right);
        float diffuse=max(0.,dot(n,l));
        float fresnel=pow(1.-clamp(dot(n,-d),0.,1.),3.);
        float ao=1.;
        float shadow=1.;
        for(int i=0;i<5;i++){
            float s=e*(3.+float(i*i)*6.);
            ao-=.19*clamp(1.-dist(p+n*s)/s,0.,1.);
            shadow=min(shadow,clamp(2.5*dist(p+n*e*2.+l*s)/s,0.,1.));
        }
        ao*=ao;
        float metal=exp(-hit.z*2.);
        float spec=pow(max(0.,dot(n,normalize(l-d))),42.)*.9;
        float vein=pow(max(0.,1.-hit.y*24.),4.);
        vec3 albedo=mix(key,vec3(.68,.72,.74),smoothstep(.08,.62,hit.y)*.56);
        float pulse=.48+.52*sin(time*1.8-7.*length(p-ro)+hit.z*5.);
        if(tunnel){
            vein=max(vein,exp(-100.*abs(fract(p.z*.5+.5)-.5)));
            pulse=.5+.5*cos(p.z*3.14159+time*1.3);
            diffuse=max(0.,dot(n,normalize(ro-p+vec3(.1,.1,-.4))));
            shadow=.6;
            albedo*=.1+.88*pow(.5+.5*cos(p.z*6.283185),2.);
            spec*=.45;
        }
        vec3 base=albedo*(.09+.25*max(0.,n.y)+1.45*diffuse*(.22+.78*shadow));
        base+=vec3(1.,.94,.84)*spec*shadow+key*fresnel*(.35+metal);
        col=base*ao+glow*(vein*(.25+4.*pulse)*(.22+.78*ao)+.033*metal);
        col=mix(col,sky(d)*2.,smoothstep(2.,9.,t)*.8);
    }
    if(tunnel){
        col*=.65;
        col+=key*(.001*t+2.5*pow(max(0.,-d.z),185.));
        col+=glow*.14*pow(max(0.,-d.z),33.);
    }
    col+=glow*light*.44+key*mist*mist*.04;
    col*=1.15/(1.+.22*dot(uv,uv));
    col=col*(2.51*col+.03)/(col*(2.43*col+.59)+.14);
    col=pow(clamp(col,0.,1.),vec3(.4545));
    frag=vec4(col+(noise-.5)*.009,1.);
}
