%% Original multiplicative-update solver for GNMFOS
% var       : Initial nonnegative matrices {W,H}
% ngmar     : Data matrix whose columns are samples
% alpha     : Graph regularization parameter
%
% GNMFOS uses the weak orthogonality term H^k(H^{k-1})'-I. Its published
% multiplicative updates are retained because replacing them by PALM would
% change the original iteration-dependent model.

function [var,loss,timerun]=GNMFOS(var,ngmar,maxiteropt,stopindex,~,alpha)

if(length(var)~=2)
    error('GNMFOS requires two initial matrices {W,H}.');
end

if(alpha<0)
    error('The graph regularization parameter must be nonnegative.');
end

alphaI=0.01;
ngmar=max(double(ngmar),0);
W=max(double(var{1}),eps);
H=max(double(var{2}),eps);

if(size(W,1)~=size(ngmar,1) || size(H,2)~=size(ngmar,2) || size(W,2)~=size(H,1))
    error('The dimensions of W, H and ngmar are incompatible.');
end

t1=tic;
[Lapk,S]=GraphLaplace(ngmar,5);
D=spdiags(sum(S,2),0,size(S,1),size(S,2));
matI=eye(size(H,1));
Hprevious=H;
loss=zeros(1,maxiteropt+1);
timerun=zeros(1,maxiteropt+1);
loss(1)=ObjectiveValue(W,H,Hprevious,ngmar,Lapk,alpha,alphaI,matI);
lastiter=maxiteropt;

for i=1:maxiteropt
    WK=W;
    HK=H;

    numeratorW=ngmar*H';
    denominatorW=W*(H*H');
    W=W.*(numeratorW./max(denominatorW,eps));

    numeratorH=W'*ngmar+alphaI*Hprevious+alpha*H*S;
    denominatorH=(W'*W)*H+alphaI*H*(Hprevious'*Hprevious)+alpha*H*D;
    H=H.*(numeratorH./max(denominatorH,eps));
    H=max(H,eps);

    loss(i+1)=ObjectiveValue(W,H,Hprevious,ngmar,Lapk,alpha,alphaI,matI);
    timerun(i+1)=toc(t1);
    Hprevious=HK;

    check1=norm(W-WK,'fro')^2+norm(H-HK,'fro')^2;
    check2=norm(WK,'fro')^2+norm(HK,'fro')^2;
    Res=sqrt(check1)/max(sqrt(check2),eps);
    stop=stopcheck(Res,timerun,stopindex);

    if(stop==1)
        lastiter=i;
        break;
    end
end

loss=loss(1:lastiter+1);
timerun=timerun(1:lastiter+1);
var{1}=W;
var{2}=H;

end


function value=ObjectiveValue(W,H,Hprevious,ngmar,Lapk,alpha,alphaI,matI)

value=0.5*norm(ngmar-W*H,'fro')^2;
value=value+alphaI/2*norm(H*Hprevious'-matI,'fro')^2;
value=value+alpha/2*trace(H*Lapk*H');
value=real(value);

end
