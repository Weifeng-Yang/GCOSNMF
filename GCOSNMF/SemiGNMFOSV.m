%% Original auxiliary-variable solver for Semi-GNMFOSV
% var       : Initial matrices {W,H}, where W is signed and H is nonnegative
% lambda    : Graph regularization parameter
% alpha1    : Auxiliary orthogonality parameter
% alpha2    : Auxiliary consistency parameter
%
% The auxiliary variable V is retained because it is part of the published
% reformulation used to approximate orthogonality.

function [var,loss,timerun]=SemiGNMFOSV(var,ngmar,maxiteropt,stopindex,lambda,alpha1,alpha2)

if(length(var)~=2)
    error('SemiGNMFOSV requires two initial matrices {W,H}.');
end

if(lambda<0 || alpha1<0 || alpha2<0)
    error('All regularization parameters must be nonnegative.');
end

ngmar=double(ngmar);
Wbasis=double(var{1});
H=max(double(var{2}),eps);
V=H;
t1=tic;
[Lapk,S]=GraphLaplace(ngmar,5);
D=spdiags(sum(S,2),0,size(S,1),size(S,2));
loss=zeros(1,maxiteropt+1);
timerun=zeros(1,maxiteropt+1);
loss(1)=ObjectiveValue(Wbasis,V,H,ngmar,Lapk,lambda,alpha1,alpha2);
lastiter=maxiteropt;

for i=1:maxiteropt
    WK=Wbasis;
    VK=V;
    HK=H;

    Wbasis=ngmar*H'*pinv(H*H');
    numeratorV=(alpha1+alpha2)*H;
    denominatorV=alpha1*V*(H'*H)+alpha2*V;
    V=V.*sqrt(max(numeratorV,0)./max(denominatorV,eps));
    V=max(V,eps);

    A=Wbasis'*ngmar;
    B=Wbasis'*Wbasis;
    numeratorH=PositivePart(A)+NegativePart(B)*H+lambda*H*S+(alpha1+alpha2)*V;
    denominatorH=NegativePart(A)+PositivePart(B)*H+lambda*H*D+alpha1*H*(V'*V)+alpha2*H;
    H=H.*sqrt(max(numeratorH,0)./max(denominatorH,eps));
    H=max(H,eps);

    loss(i+1)=ObjectiveValue(Wbasis,V,H,ngmar,Lapk,lambda,alpha1,alpha2);
    timerun(i+1)=toc(t1);
    check1=norm(Wbasis-WK,'fro')^2+norm(V-VK,'fro')^2+norm(H-HK,'fro')^2;
    check2=norm(WK,'fro')^2+norm(VK,'fro')^2+norm(HK,'fro')^2;
    Res=sqrt(check1)/max(sqrt(check2),eps);
    stop=stopcheck(Res,timerun,stopindex);

    if(stop==1)
        lastiter=i;
        break;
    end
end

loss=loss(1:lastiter+1);
timerun=timerun(1:lastiter+1);
var{1}=Wbasis;
var{2}=V;
var{3}=H;

end


function value=ObjectiveValue(Wbasis,V,H,ngmar,Lapk,lambda,alpha1,alpha2)

rank=size(H,1);
value=0.5*norm(ngmar-Wbasis*H,'fro')^2;
value=value+lambda/2*trace(H*Lapk*H');
value=value+alpha1/2*norm(eye(rank)-H*V','fro')^2;
value=value+alpha2/2*norm(V-H,'fro')^2;
value=real(value);

end


function X=PositivePart(X)

X=(abs(X)+X)/2;

end


function X=NegativePart(X)

X=(abs(X)-X)/2;

end
