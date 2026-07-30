%% Construct the sample graph Laplacian
% ngmar     : Data matrix whose columns are samples
% neighbors : Number of nearest neighbors
%
% The graph uses the common 0-1 nearest-neighbor weighting scheme employed
% by the graph-regularized comparison methods.

function [L,W]=GraphLaplace(ngmar,neighbors)

ngmar=double(ngmar);
sample=size(ngmar,2);
signature=[size(ngmar),sum(ngmar(:)),sum(ngmar(:).^2),neighbors];
persistent graphsignature graphL graphW

if(~isempty(graphsignature))
    for i=1:length(graphsignature)
        if(isequal(signature,graphsignature{i}))
            L=graphL{i};
            W=graphW{i};
            return;
        end
    end
end

if(sample<=1)
    L=sparse(sample,sample);
    W=sparse(sample,sample);
    return;
end

neighbors=min(max(round(neighbors),1),sample-1);
sampleNorm=sum(ngmar.^2,1);
distance=sampleNorm'+sampleNorm-2*(ngmar'*ngmar);
distance=max(distance,0);
distance(1:sample+1:end)=inf;

[~,indexSort]=sort(distance,2,'ascend');
indexNeighbor=indexSort(:,1:neighbors);

row=repmat((1:sample)',neighbors,1);
column=indexNeighbor(:);
W=sparse(row,column,1,sample,sample);
W=max(W,W');
W=W-spdiags(diag(W),0,sample,sample);
degree=sum(W,2);
L=spdiags(degree,0,sample,sample)-W;

graphsignature=[{signature},graphsignature];
graphL=[{L},graphL];
graphW=[{W},graphW];

if(length(graphsignature)>2)
    graphsignature=graphsignature(1:2);
    graphL=graphL(1:2);
    graphW=graphW(1:2);
end

end
